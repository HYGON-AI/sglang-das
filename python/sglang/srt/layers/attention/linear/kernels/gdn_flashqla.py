# SPDX-License-Identifier: Apache-2.0
"""FlashQLA paged GDN on gfx946 with V-first BF16 and FP32 state pools."""

from typing import Optional

import torch

from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.utils import is_gfx946

_HEAD_DIM = 128
_REPLAY_ARGS = (
    "replayssm_d",
    "replayssm_k",
    "replayssm_g",
    "replayssm_write_pos",
    "replayssm_force_flush",
)


def _supports_pool(state, indices, batch, heads, device, state_dtypes):
    return (
        state.ndim == 4
        and state.shape[1:] == (heads, _HEAD_DIM, _HEAD_DIM)
        and state.dtype in state_dtypes
        and state.device == device
        and state.stride()[1:] == (_HEAD_DIM**2, _HEAD_DIM, 1)
        and state.stride(0) >= heads * _HEAD_DIM**2
        and state.stride(0) % 4 == 0
        and state.data_ptr() % 16 == 0
        and indices is not None
        and indices.shape == (batch,)
        and indices.dtype in (torch.int32, torch.int64)
        and indices.device == device
        and indices.is_contiguous()
    )


def _supports_qkv(q, k, v):
    return (
        q.ndim == k.ndim == v.ndim == 4
        and q.shape == k.shape
        and q.shape[:2] == v.shape[:2]
        and q.shape[0] == 1
        and q.shape[1] > 0
        and q.shape[3] == v.shape[3] == _HEAD_DIM
        and q.shape[2] > 0
        and v.shape[2] > 0
        and v.shape[2] % q.shape[2] == 0
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.device == k.device == v.device
        and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
        and q.is_cuda
    )


def _supports_gating(a, b, a_log, dt_bias, batch, heads, device):
    return (
        a.shape == b.shape
        and a.shape in ((batch, heads), (batch, 1, heads))
        and a.dtype == b.dtype
        and a.dtype in (torch.bfloat16, torch.float32)
        and a_log.shape == dt_bias.shape == (heads,)
        and a_log.dtype == torch.float32
        and dt_bias.dtype in (torch.bfloat16, torch.float32)
        and a.device == b.device == a_log.device == dt_bias.device == device
    )


class FlashQlaGDNKernel(TritonGDNKernel):
    supports_packed_decode = True

    def __init__(self):
        super().__init__()
        if not is_gfx946():
            raise ValueError("The FlashQLA GDN backend requires gfx946.")
        import flash_qla

        library = flash_qla.load_library()
        if not hasattr(library, "flash_qla_fwd_paged") or not hasattr(
            library, "flash_qla_decode_paged"
        ):
            raise RuntimeError(
                "The FlashQLA GDN backend requires native paged Prefill and Decode. "
                "Select the FlashQLA paged wheel."
            )
        self._flash_qla = flash_qla
        self._state_dtypes = (torch.float32,)
        if (
            hasattr(flash_qla, "FLASH_QLA_FWD_STATE_FLAG_INIT_BF16")
            and hasattr(flash_qla, "FLASH_QLA_FWD_STATE_FLAG_HT_BF16")
            and hasattr(flash_qla.FlashQlaDecodePagedParams, "state_is_bf16")
        ):
            self._state_dtypes += (torch.bfloat16,)

    def _decode_paged(self, q, k, v, a, b, a_log, dt_bias, state, indices, scale):
        out, _ = self._flash_qla.decode_paged(
            q,
            k,
            v,
            state,
            cache_indices=indices,
            a=a,
            b=b,
            a_log=a_log,
            dt_bias=dt_bias,
            scale=scale,
            state_v_first=True,
            use_qk_l2norm=True,
            inplace_state=True,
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
        if mixed_qkv.ndim == 2 and head_v_dim == _HEAD_DIM:
            batch, width = mixed_qkv.shape
            value_width = num_v_heads * _HEAD_DIM
            qk_width = width - value_width
            key_heads, remainder = divmod(qk_width, 2 * _HEAD_DIM)
            if (
                batch > 0
                and key_heads > 0
                and remainder == 0
                and num_v_heads > 0
                and num_v_heads % key_heads == 0
                and mixed_qkv.dtype == torch.bfloat16
                and mixed_qkv.is_cuda
                and mixed_qkv.stride(-1) == 1
                and not any(kwargs.get(arg) is not None for arg in _REPLAY_ARGS)
                and _supports_pool(
                    ssm_states,
                    cache_indices,
                    batch,
                    num_v_heads,
                    mixed_qkv.device,
                    self._state_dtypes,
                )
                and _supports_gating(
                    a, b, A_log, dt_bias, batch, num_v_heads, mixed_qkv.device
                )
            ):
                q, k, v = mixed_qkv.split(
                    (qk_width // 2, qk_width // 2, value_width), dim=-1
                )
                return self._decode_paged(
                    q.view(batch, key_heads, _HEAD_DIM),
                    k.view(batch, key_heads, _HEAD_DIM),
                    v.view(batch, num_v_heads, _HEAD_DIM),
                    a,
                    b,
                    A_log,
                    dt_bias,
                    ssm_states,
                    cache_indices,
                    scale,
                )
        return super().packed_decode(
            mixed_qkv,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
            **kwargs,
        )

    def decode(
        self,
        q,
        k,
        v,
        a,
        b,
        *,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        query_start_loc,
        **kwargs,
    ):
        if (
            _supports_qkv(q, k, v)
            and query_start_loc is not None
            and query_start_loc.numel() == q.shape[1] + 1
            and not any(kwargs.get(arg) is not None for arg in _REPLAY_ARGS)
            and _supports_pool(
                ssm_states,
                cache_indices,
                q.shape[1],
                v.shape[2],
                q.device,
                self._state_dtypes,
            )
            and _supports_gating(a, b, A_log, dt_bias, q.shape[1], v.shape[2], q.device)
        ):
            return self._decode_paged(
                q[0],
                k[0],
                v[0],
                a,
                b,
                A_log,
                dt_bias,
                ssm_states,
                cache_indices,
                kwargs.get("scale", _HEAD_DIM**-0.5),
            )
        return super().decode(
            q,
            k,
            v,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )

    def extend(
        self,
        q,
        k,
        v,
        g,
        beta,
        *,
        ssm_states,
        cache_indices: Optional[torch.Tensor],
        query_start_loc,
        **kwargs,
    ):
        g_input = g.unsqueeze(0) if g.ndim == 2 else g
        beta_input = beta.unsqueeze(0) if beta.ndim == 2 else beta
        if (
            _supports_qkv(q, k, v)
            and query_start_loc is not None
            and query_start_loc.ndim == 1
            and query_start_loc.numel() >= 2
            and query_start_loc.dtype in (torch.int32, torch.int64)
            and query_start_loc.device == q.device
            and not kwargs.get("num_state_checkpoints")
            and not kwargs.get("requires_intermediate_ssm")
            and _supports_pool(
                ssm_states,
                cache_indices,
                query_start_loc.numel() - 1,
                v.shape[2],
                q.device,
                self._state_dtypes,
            )
            and g_input.shape == beta_input.shape == v.shape[:3]
            and g_input.device == beta_input.device == q.device
            # Varlen fwd prepares host chunk offsets if no precomputed plan is passed.
            and not torch.cuda.is_current_stream_capturing()
        ):
            result = self._flash_qla.fwd(
                q,
                k,
                v,
                g_input.to(torch.float32, copy=False),
                beta_input.to(torch.float32, copy=False),
                initial_state=ssm_states,
                cache_indices=cache_indices,
                inplace_state=True,
                has_initial_state=True,
                output_final_state=True,
                cu_seqlens=query_start_loc.to(torch.int64, copy=False),
                state_v_first=True,
                use_qk_l2norm=True,
            )
            return result["o"], None, None
        return super().extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )
