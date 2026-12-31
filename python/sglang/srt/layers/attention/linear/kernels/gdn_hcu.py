# SPDX-License-Identifier: Apache-2.0
"""V-first GDN state updates for Qwen3.5 on gfx946."""

from itertools import accumulate
from typing import NamedTuple

import torch

from sglang.srt.utils.common import rank0_log


class _ExtendPlan(NamedTuple):
    host_cu: tuple[int, ...]
    cu: torch.Tensor
    offsets: torch.Tensor
    chunks: int
    initial: torch.Tensor
    initial_u8: torch.Tensor


def supports_gdn_state_pool(cache, tp_size: int, *, allow_gqa4: bool) -> bool:
    """Check the local convolution window and V-first recurrent cache together."""
    conv, state = cache.conv[0], cache.temporal
    # The supported models have 16 global K heads and either 32 or 64 V heads.
    if tp_size <= 0 or 16 % tp_size or conv.ndim != 4 or state.ndim != 5:
        return False
    k_heads = 16 // tp_size
    v_heads = state.shape[-3]
    return (
        (v_heads == 2 * k_heads or (allow_gqa4 and v_heads == 4 * k_heads))
        and conv.shape[:2] == state.shape[:2]
        and conv.shape[-2:] == ((2 * k_heads + v_heads) * 128, 3)
        and state.shape[-2:] == (128, 128)
        and conv.dtype == state.dtype == torch.bfloat16
        and conv.is_contiguous()
        and state.is_contiguous()
    )


class HcuLinearGDNKernel:
    supports_packed_decode = True
    uses_state_checkpoints = False

    def __init__(self):
        try:
            import hcu_linear_attn as hla
        except ImportError as exc:
            raise ImportError(
                "Install hcu-linear-attn to use --linear-attn-backend hcu_linear_attn"
            ) from exc

        self.lib = hla.load_library()
        self.gdn = hla.HybridLinearAttnAdapter(
            "gdn", state_v_first=True, use_qk_l2norm=True, norm_before_gate=True
        )
        rank0_log(f"HCU GDN uses {hla.__file__} (V-first, raw A/B, QK L2)")

    def plan_extend(self, batch, meta) -> _ExtendPlan:
        # Use scheduler CPU lengths. Never read device lengths back in a layer.
        lens = batch.extend_seq_lens_cpu
        if lens is None or (isinstance(lens, torch.Tensor) and lens.is_cuda):
            raise ValueError("HCU GDN requires host extend lengths")
        host_cu = tuple(accumulate(map(int, lens), initial=0))
        loc = meta.query_start_loc
        if len(host_cu) != loc.numel() or len(lens) != meta.mamba_cache_indices.numel():
            raise ValueError("HCU GDN extend lengths, boundaries and slots disagree")
        offsets, chunks = self.lib.prepare_varlen_chunk_offsets(host_cu, host_cu[-1])
        offsets_gpu = torch.tensor(
            offsets, dtype=torch.int64, device="cpu", pin_memory=loc.is_cuda
        ).to(loc.device, non_blocking=True)
        initial = batch.extend_prefix_lens > 0
        return _ExtendPlan(
            host_cu, loc.to(torch.int64), offsets_gpu, chunks, initial, initial.byte()
        )

    @staticmethod
    def _views(qkv, hv, d):
        # One Q/K head serves two (35B) or four (122B) V heads.
        vdim = hv * d
        qdim = (qkv.shape[-1] - vdim) // 2
        hk = qdim // d
        q, k, v = qkv.split((qdim, qdim, vdim), dim=-1)
        return q.view(-1, hk, d), k.view(-1, hk, d), v.view(-1, hv, d)

    def extend_paged(self, layer, plan: _ExtendPlan, qkv, a, b, pool, slots):
        q, k, v = self._views(qkv, layer.num_v_heads, layer.head_v_dim)
        out = self.gdn.extend(
            q,
            k,
            v,
            None,
            None,
            ssm_states=pool,
            cache_indices=slots,
            cu_seqlens=plan.cu,
            host_cu_seqlens=plan.host_cu,
            chunk_offsets=plan.offsets,
            total_chunks=plan.chunks,
            has_initial_state=plan.initial_u8,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            raw_a=a,
            raw_b=b,
            fuse_beta_sigmoid=True,
            scale=layer.head_k_dim**-0.5,
        )
        return out.unsqueeze(0)

    def packed_decode(
        self,
        mixed_qkv,
        a,
        b,
        *,
        A_log,
        dt_bias,
        scale,
        ssm_states,
        cache_indices,
        num_v_heads,
        head_v_dim,
        **kwargs,
    ):
        # The normal packed path has already advanced convolution exactly once.
        q, k, v = self._views(mixed_qkv, num_v_heads, head_v_dim)
        out = self.gdn.decode(
            q,
            k,
            v,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            A_log=A_log,
            dt_bias=dt_bias,
            a=a,
            b=b,
            scale=scale,
            fuse_beta_sigmoid=True,
        )
        return out.unsqueeze(0)

    def super_decode(self, layer, qkvz, ba, conv, pool, slots, weight, eps):
        # Owns both state writes and the output norm. Do not run a second
        # conv, recurrent update or RMSNorm on these same buffers.
        out = self.gdn.super_decode(
            ssm_states=pool,
            cache_indices=slots,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            conv_state=conv,
            conv_weight=layer.conv_weights,
            conv_bias=layer.bias,
            norm_weight=weight,
            rms_eps=eps,
            mixed_qkvz=qkvz,
            mixed_ba=ba,
            scale=layer.head_k_dim**-0.5,
            num_q_heads=layer.num_q_heads,
            num_v_heads=layer.num_v_heads,
        )
        return out.flatten(1)
