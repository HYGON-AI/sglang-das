from __future__ import annotations

import logging
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Callable, Optional

import torch

logger = logging.getLogger(__name__)

# Ordered HCU FlashMLA sparse prefill query-head buckets probed in ascending
# order. Including 32 lets future FlashMLA wheels unlock native h_q=32
# automatically while falling back cleanly to 64 on current wheels.
_HCU_FLASHMLA_SPARSE_CANDIDATE_Q_HEADS: tuple[int, ...] = (8, 16, 32, 64)
_HCU_FLASHMLA_SPARSE_BASE_Q_HEADS: int = 64
_HCU_FLASHMLA_SPARSE_PROBE_TOPK: int = 128

_HCU_SPARSE_TARGET_Q_HEADS_CACHE: dict[
    tuple[int, int, int, torch.dtype, torch.dtype, bool, bool, Optional[int]], int
] = {}


def get_flashmla_op(name: str, *, is_hcu: bool) -> Callable[..., Any]:
    module_name = "flash_mla.flash_mla_interface" if is_hcu else "sgl_kernel.flash_mla"
    return getattr(import_module(module_name), name)


def _is_stream_capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    is_capturing = getattr(torch.cuda, "is_current_stream_capturing", None)
    if is_capturing is None:
        return False
    try:
        return bool(is_capturing())
    except (AssertionError, RuntimeError):
        return False


def _probe_hcu_flashmla_sparse_candidate(
    *,
    candidate_heads: int,
    head_dim: int,
    v_head_dim: int,
    dtype: torch.dtype,
    kv_dtype: torch.dtype,
    device: torch.device,
    has_sink: bool,
    raw_sparse_prefill_fwd: Optional[Callable[..., Any]],
    flash_mla_sparse_fwd: Optional[Callable[..., Any]],
) -> bool:
    q = torch.zeros((1, candidate_heads, head_dim), dtype=dtype, device=device)
    kv = torch.zeros((1, 1, head_dim), dtype=kv_dtype, device=device)
    indices = torch.full(
        (1, 1, _HCU_FLASHMLA_SPARSE_PROBE_TOPK),
        -1,
        dtype=torch.int32,
        device=device,
    )
    # Keep at least one valid token index so HCU kernels that reject all -1
    # rows do not fail the capability probe for unrelated reasons.
    indices[0, 0, 0] = 0
    sm_scale = head_dim**-0.5

    try:
        if raw_sparse_prefill_fwd is not None and not has_sink:
            raw_sparse_prefill_fwd(q, kv, indices, sm_scale, v_head_dim, None, None)
        elif flash_mla_sparse_fwd is not None:
            kwargs: dict[str, Any] = {
                "q": q,
                "kv": kv,
                "indices": indices,
                "sm_scale": sm_scale,
                "d_v": v_head_dim,
            }
            if has_sink:
                kwargs["attn_sink"] = torch.zeros(
                    candidate_heads, dtype=torch.float32, device=device
                )
            flash_mla_sparse_fwd(**kwargs)
        else:
            return False
    except (RuntimeError, ValueError, NotImplementedError, TypeError):
        return False
    return True


def resolve_flashmla_sparse_q_heads(
    num_heads: int,
    *,
    is_hcu: bool,
    device_sm_major: int,
    head_dim: int,
    v_head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    kv_dtype: Optional[torch.dtype] = None,
    has_sink: bool = False,
    raw_sparse_prefill_fwd: Optional[Callable[..., Any]] = None,
    flash_mla_sparse_fwd: Optional[Callable[..., Any]] = None,
) -> int:
    """Resolve the target query-head count required by FlashMLA sparse prefill.

    Non-HCU GPUs preserve the Hopper (64) / Blackwell (128) alignment contract.
    HCU probes and caches the smallest kernel-supported head bucket at or above
    ``num_heads`` (falling back to 64, or a multiple of 64 when > 64).
    """
    if not is_hcu:
        required_padding = 128 if device_sm_major >= 10 else 64
        if num_heads % required_padding == 0:
            return num_heads
        assert required_padding % num_heads == 0, (
            f"num_heads {num_heads} cannot be padded to {required_padding}. "
            f"TP size may be too large for this model."
        )
        return required_padding

    base = _HCU_FLASHMLA_SPARSE_BASE_Q_HEADS
    if num_heads % base == 0:
        return num_heads
    if num_heads > base:
        return ((num_heads + base - 1) // base) * base

    resolved_kv_dtype = dtype if kv_dtype is None else kv_dtype
    use_raw_entry = raw_sparse_prefill_fwd is not None and not has_sink
    cache_key = (
        num_heads,
        head_dim,
        v_head_dim,
        dtype,
        resolved_kv_dtype,
        has_sink,
        use_raw_entry,
        device.index,
    )
    cached = _HCU_SPARSE_TARGET_Q_HEADS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # Never allocate/launch probe kernels inside CUDA graph capture; fall back
    # conservatively without poisoning the cache for subsequent eager calls.
    if _is_stream_capturing(device):
        return base

    target_q_heads = base
    for candidate in _HCU_FLASHMLA_SPARSE_CANDIDATE_Q_HEADS:
        if candidate < num_heads:
            continue
        if candidate >= base:
            break
        if _probe_hcu_flashmla_sparse_candidate(
            candidate_heads=candidate,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            dtype=dtype,
            kv_dtype=resolved_kv_dtype,
            device=device,
            has_sink=has_sink,
            raw_sparse_prefill_fwd=raw_sparse_prefill_fwd,
            flash_mla_sparse_fwd=flash_mla_sparse_fwd,
        ):
            target_q_heads = candidate
            break

    _HCU_SPARSE_TARGET_Q_HEADS_CACHE[cache_key] = target_q_heads
    logger.info(
        "Resolved HCU FlashMLA sparse prefill q-heads: num_heads=%d -> "
        "target_q_heads=%d (head_dim=%d, v_head_dim=%d, dtype=%s, "
        "has_sink=%s, raw_entry=%s)",
        num_heads,
        target_q_heads,
        head_dim,
        v_head_dim,
        dtype,
        has_sink,
        use_raw_entry,
    )
    return target_q_heads


@dataclass(frozen=True)
class DSAFlashMLAMetadata:
    """Metadata needed only by FlashMLA.

    CUDA FlashMLA stores scheduler metadata in tensors. HCU FlashMLA stores it
    in a mutable backend object and initializes the object's tensor fields on
    the first kernel invocation.
    """

    flashmla_metadata: Any
    num_splits: Optional[torch.Tensor]

    def slice(self, sli) -> DSAFlashMLAMetadata:
        return DSAFlashMLAMetadata(
            flashmla_metadata=self.flashmla_metadata,
            num_splits=(None if self.num_splits is None else self.num_splits[sli]),
        )

    def copy_(self, other: DSAFlashMLAMetadata) -> None:
        if isinstance(self.flashmla_metadata, torch.Tensor) and isinstance(
            other.flashmla_metadata, torch.Tensor
        ):
            self.flashmla_metadata.copy_(other.flashmla_metadata)
        else:
            object.__setattr__(self, "flashmla_metadata", other.flashmla_metadata)

        if isinstance(self.num_splits, torch.Tensor) and isinstance(
            other.num_splits, torch.Tensor
        ):
            self.num_splits.copy_(other.num_splits)
        else:
            object.__setattr__(self, "num_splits", other.num_splits)


def can_fuse_flashmla_metadata(
    *metadatas: Optional[DSAFlashMLAMetadata],
) -> bool:
    return all(
        metadata is not None
        and isinstance(metadata.flashmla_metadata, torch.Tensor)
        and isinstance(metadata.num_splits, torch.Tensor)
        for metadata in metadatas
    )


def refresh_flashmla_metadata(
    destination: DSAFlashMLAMetadata,
    source: DSAFlashMLAMetadata,
    sli,
    *,
    is_hcu: bool,
) -> DSAFlashMLAMetadata:
    """Return the metadata wrapper the next forward must retain.

    Tensor metadata is refreshed in-place so captured data pointers stay
    stable. HCU scheduler objects carry shape-bound mutable state, so callers
    must retain the fresh source object instead of mutating a sliced temporary
    wrapper that the forward never reads.
    """

    if is_hcu:
        return source
    destination_view = destination.slice(sli)
    destination_view.copy_(source)
    return destination_view


def wrap_flashmla_metadata_result(
    result: tuple[Any, Optional[torch.Tensor]], *, is_hcu: bool
) -> DSAFlashMLAMetadata:
    flashmla_metadata, num_splits = result
    if is_hcu:
        num_splits = getattr(flashmla_metadata, "num_splits", num_splits)
    return DSAFlashMLAMetadata(
        flashmla_metadata=flashmla_metadata,
        num_splits=num_splits,
    )
