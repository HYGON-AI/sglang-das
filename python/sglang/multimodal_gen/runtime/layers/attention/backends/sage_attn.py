# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0


import torch
from sageattention import sageattn

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (  # FlashAttentionMetadata,
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.utils import is_hcu

logger = init_logger(__name__)


def _trailing_padding_used_len(
    *,
    total_tokens: int,
    max_seqlen: int,
    bounds: tuple[int, ...],
) -> int | None:
    """Return live token count for H3-style [0, used, total] trailing padding."""
    if len(bounds) != 3:
        return None
    start, used, total = bounds
    if start != 0 or used >= total or total != total_tokens or used != max_seqlen:
        return None
    return used


class SageAttentionBackend(AttentionBackend):

    @classmethod
    def supports_ring_rotation(cls) -> bool:
        return not is_hcu()

    accept_output_buffer: bool = True

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [32, 64, 96, 128, 160, 192, 224, 256]

    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.SAGE_ATTN

    @staticmethod
    def get_impl_cls() -> type["SageAttentionImpl"]:
        return SageAttentionImpl


class SageAttentionImpl(AttentionImpl):

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.packed_trailing_padding = extra_impl_args.get(
            "packed_trailing_padding", False
        )
        self.dropout = extra_impl_args.get("dropout_p", 0.0)
        if is_hcu() and self.dropout:
            raise ValueError("HCU SageAttention requires zero dropout.")

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
        *,
        return_softmax_lse: bool = False,
    ) -> torch.Tensor:
        output = sageattn(
            query,
            key,
            value,
            # since input is (batch_size, seq_len, head_num, head_dim)
            tensor_layout="NHD",
            is_causal=self.causal,
            sm_scale=self.softmax_scale,
            return_lse=return_softmax_lse,
        )
        if return_softmax_lse:
            output, softmax_lse = output
            return output, softmax_lse
        return output

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        bounds = (
            cu_seqlens_host
            if cu_seqlens_host is not None
            else tuple(int(x) for x in cu_seqlens.tolist())
        )
        hcu = is_hcu()
        if hcu and any(right < left for left, right in zip(bounds, bounds[1:])):
            raise ValueError("packed sequence offsets must be nondecreasing")
        used = (
            _trailing_padding_used_len(
                total_tokens=query.shape[0], max_seqlen=max_seqlen, bounds=bounds
            )
            if self.packed_trailing_padding
            else None
        )
        if used == 0:
            return torch.zeros_like(query)
        padded = None
        if used is not None:
            padded = torch.zeros_like(query)
            query, key, value = query[:used], key[:used], value[:used]
            cu_seqlens, bounds = cu_seqlens[:2], bounds[:2]
        if hcu:
            from sageattention import sageattn_varlen

            if query.shape[0] == 0:
                return torch.empty_like(query)
            if any(right == left for left, right in zip(bounds, bounds[1:])):
                bounds = tuple(dict.fromkeys(bounds))
                cu_seqlens = torch.tensor(
                    bounds, dtype=torch.int32, device=query.device
                )
            cu_seqlens = cu_seqlens.to(device=query.device, dtype=torch.int32).contiguous()
            native_max_seqlen = max(
                max_seqlen, max(right - left for left, right in zip(bounds, bounds[1:]))
            )
            output = sageattn_varlen(
                query.contiguous(),
                key.contiguous(),
                value.contiguous(),
                cu_seqlens,
                cu_seqlens,
                native_max_seqlen,
                native_max_seqlen,
                is_causal=self.causal,
                sm_scale=self.softmax_scale,
            )
            output = output[0] if isinstance(output, (tuple, list)) else output
        else:
            output = self._sage_packed(
                query.contiguous(), key.contiguous(), value.contiguous(), bounds=bounds
            )
        if padded is not None:
            padded[:used] = output
            return padded
        return output

    def _sage_packed(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        bounds: tuple[int, ...],
    ) -> torch.Tensor:
        output = torch.empty_like(query)
        for start, stop in zip(bounds[:-1], bounds[1:]):
            if start == stop:
                continue
            output[start:stop] = self.forward(
                query[start:stop].unsqueeze(0),
                key[start:stop].unsqueeze(0),
                value[start:stop].unsqueeze(0),
                None,
            )[0]
        return output
