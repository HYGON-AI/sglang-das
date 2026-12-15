# SPDX-License-Identifier: Apache-2.0

from numbers import Real

import torch
from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import SDPAImpl
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.server_args import get_global_server_args


class SpargeAttentionBackend(AttentionBackend):
    @staticmethod
    def get_supported_head_sizes() -> tuple[int, ...]:
        return (64, 128)

    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.SPARGE_ATTN

    @staticmethod
    def get_impl_cls() -> type["SpargeAttentionImpl"]:
        return SpargeAttentionImpl


class SpargeAttentionImpl(SDPAImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        super().__init__(
            num_heads,
            head_size,
            causal,
            softmax_scale,
            num_kv_heads,
            prefix,
            **extra_impl_args,
        )
        if head_size not in SpargeAttentionBackend.get_supported_head_sizes():
            raise ValueError("SpargeAttention supports head sizes 64 and 128.")
        if num_kv_heads is not None and num_kv_heads != num_heads:
            raise ValueError(
                "SpargeAttention does not support grouped-query attention."
            )
        if self.dropout:
            raise ValueError("SpargeAttention requires zero dropout.")
        config = get_global_server_args().attention_backend_config or {}
        topk = config.get("topk", 0.5)
        if isinstance(topk, bool) or not isinstance(topk, Real) or not 0 < topk <= 1:
            raise ValueError("SpargeAttention 'topk' must be a number in (0, 1].")
        self.topk = float(topk)
        self.packed_trailing_padding = extra_impl_args.get(
            "packed_trailing_padding", False
        )

    def forward(self, query, key, value, attn_metadata):
        if query.shape != key.shape or query.shape[1] < 128:
            return super().forward(query, key, value, attn_metadata).contiguous()
        return self._attention_op(
            query,
            key,
            value,
            tensor_layout="NHD",
            is_causal=self.causal,
            scale=self.softmax_scale,
            topk=self.topk,
        ).contiguous()

    @staticmethod
    def _attention_op(query, key, value, **kwargs):
        return spas_sage2_attn_meansim_topk_cuda(
            query, key, value, output_dtype=query.dtype, **kwargs
        )

    def forward_varlen(
        self, query, key, value, *, cu_seqlens, max_seqlen, cu_seqlens_host=None
    ):
        if query.shape[0] == 0:
            return torch.empty_like(query)
        if self.packed_trailing_padding:
            bounds = (
                cu_seqlens_host
                if cu_seqlens_host is not None
                else tuple(cu_seqlens.tolist())
            )
            if (
                bounds == (0, max_seqlen, query.shape[0])
                and 0 <= max_seqlen < query.shape[0]
            ):
                output = torch.zeros_like(query)
                if max_seqlen:
                    output[:max_seqlen] = self.forward(
                        query[None, :max_seqlen],
                        key[None, :max_seqlen],
                        value[None, :max_seqlen],
                        None,
                    )[0]
                return output
        cu = (
            torch.tensor(cu_seqlens_host, dtype=torch.int32, device="cpu")
            if cu_seqlens_host is not None
            else cu_seqlens.to(dtype=torch.int32).contiguous()
        )
        return self._attention_op(
            query,
            key,
            value,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            is_causal=self.causal,
            scale=self.softmax_scale,
            topk=self.topk,
        )
