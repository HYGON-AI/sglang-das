# Copyright 2026 Hygon Information Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Small-M Triton W8A8 (channel-wise int8) dense GEMM for HCU.

lightop/hipBLASLt is throughput oriented and leaves performance on the table
for short decode batches (M <= 32 tokens per DP rank).  This module provides
a shape-specialized Triton int8 GEMM with a per-token x per-channel scale
epilogue and an optional split-K path.  It is only used when explicitly
enabled via ``SGLANG_USE_TRITON_W8A8_SMALL_M=1`` on HCU and only for the
tuned DSV4.1 dense shapes; every other call falls back to lightop in
``W8A8Int8LinearMethod.apply``.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Supported M window and per-bucket tables (empirically tuned on gfx938).
MAX_SMALL_M = 32
EARLY_M = 20


@triton.jit
def _i8_scaled_mm_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    SA_ptr,
    SB_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k * BLOCK_K
        k_mask = offs_k < k_rem
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0)
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    sa = tl.load(SA_ptr + offs_m, mask=m_mask, other=0.0)
    sb = tl.load(SB_ptr + offs_n, mask=n_mask, other=0.0)
    out = acc.to(tl.float32) * sa[:, None] * sb[None, :]
    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, out.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _i8_mm_splitk_kernel(
    A_ptr,
    B_ptr,
    P_ptr,
    M,
    N,
    K,
    stride_s,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N
    num_k_blocks = tl.cdiv(K, BLOCK_K)
    per = tl.cdiv(num_k_blocks, SPLIT_K)
    k_start = pid_s * per
    k_end = tl.minimum(k_start + per, num_k_blocks)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for kb in range(k_start, k_end):
        offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        a = tl.load(
            A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0,
        )
        b = tl.load(
            B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0,
        )
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)

    p_ptrs = P_ptr + pid_s * stride_s + offs_m[:, None] * N + offs_n[None, :]
    tl.store(p_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _i8_splitk_reduce_kernel(
    P_ptr,
    C_ptr,
    SA_ptr,
    SB_ptr,
    M,
    N,
    stride_s,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    for s in range(SPLIT_K):
        acc += tl.load(P_ptr + s * stride_s + offs, mask=mask, other=0)
    m = offs // N
    n = offs % N
    sa = tl.load(SA_ptr + m, mask=mask, other=0.0)
    sb = tl.load(SB_ptr + n, mask=mask, other=0.0)
    out = acc.to(tl.float32) * sa * sb
    tl.store(C_ptr + offs, out.to(tl.bfloat16), mask=mask)


# (N, K) -> (kind, BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages, split_k)
# Early bucket (M <= 20): all tuned shapes.
_CFG_EARLY = {
    (1280, 5120): ("SK", 32, 32, 256, 2, 2, 4),
    (512, 5120): ("SK", 32, 32, 256, 2, 2, 4),
    (32768, 1280): ("noSK", 16, 32, 256, 2, 2, 1),
    (8192, 4096): ("noSK", 16, 32, 256, 2, 2, 1),
    (5120, 8192): ("noSK", 16, 32, 256, 2, 2, 1),
    (4608, 5120): ("SK", 32, 64, 256, 4, 2, 2),
    (5120, 2304): ("noSK", 16, 32, 256, 2, 2, 1),
    (129280, 5120): ("noSK", 16, 32, 256, 2, 2, 1),
    (4096, 1280): ("noSK", 16, 32, 256, 2, 2, 1),
}
# Mid bucket (21 <= M <= 32): wq_a (1280, 5120) and shared_gate_up
# (4608, 5120) are intentionally excluded because Triton measured slower than
# the lightop baseline at M=24; they fall back.
_CFG_MID = {
    (512, 5120): ("SK", 32, 32, 256, 2, 2, 4),
    (32768, 1280): ("noSK", 32, 64, 128, 4, 2, 1),
    (8192, 4096): ("noSK", 32, 64, 256, 4, 2, 1),
    (5120, 8192): ("SK", 32, 64, 128, 4, 2, 2),
    (5120, 2304): ("noSK", 32, 32, 256, 2, 2, 1),
    (129280, 5120): ("noSK", 32, 32, 256, 2, 2, 1),
    (4096, 1280): ("noSK", 32, 32, 256, 2, 2, 1),
}

# Keys whose kernel launch raised; skip them on subsequent calls to guarantee
# a fast fallback to lightop without retrying a broken configuration.
_FAILED_KEYS: set[tuple[int, int, int]] = set()
_FAILED_WARNED: set[tuple[int, int, int]] = set()


def select_small_m_config(m: int, n: int, k: int):
    """Return the tuned config tuple for (m, n, k), or None to fall back."""
    if not (0 < m <= MAX_SMALL_M):
        return None
    table = _CFG_EARLY if m <= EARLY_M else _CFG_MID
    return table.get((n, k))


def _run_config(a, b, sa, sb, m, n, k, cfg):
    kind, block_m, block_n, block_k, num_warps, num_stages, split_k = cfg
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    if kind == "SK":
        part = torch.empty((split_k, m, n), dtype=torch.int32, device=a.device)
        grid_m = triton.cdiv(m, block_m)
        grid_n = triton.cdiv(n, block_n)
        _i8_mm_splitk_kernel[(grid_m, grid_n, split_k)](
            a,
            b,
            part,
            m,
            n,
            k,
            m * n,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            SPLIT_K=split_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        _i8_splitk_reduce_kernel[(triton.cdiv(m * n, 1024),)](
            part,
            out,
            sa,
            sb,
            m,
            n,
            m * n,
            SPLIT_K=split_k,
            BLOCK=1024,
            num_warps=4,
        )
    else:
        grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
        _i8_scaled_mm_kernel[grid](
            a,
            b,
            out,
            sa,
            sb,
            m,
            n,
            k,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


def triton_w8a8_small_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Run the small-M Triton kernel if supported, else return None.

    Contract matches the dense channel-wise W8A8 invocation from
    ``W8A8Int8LinearMethod.apply``:
      a: [M, K] int8 contiguous
      b: [K, N] int8 with stride (1, K) (transposed contiguous [N, K] weight)
      scale_a: [M, 1] float32 contiguous, scale_b: [N, 1] float32 contiguous
      out: [M, N] bfloat16; bias must be None.

    Every unsupported condition (including M > 32, untuned (N, K), non-bf16
    output, bias, non-contiguous layout, kernel failure) returns None so the
    caller falls back to the original lightop path.
    """
    if out_dtype != torch.bfloat16 or bias is not None:
        return None
    if a.dim() != 2 or b.dim() != 2:
        return None
    if a.dtype != torch.int8 or b.dtype != torch.int8:
        return None
    m, k = a.shape
    kb, n = b.shape
    if kb != k or not (0 < m <= MAX_SMALL_M):
        return None
    if not a.is_contiguous() or b.stride(0) != 1 or b.stride(1) != k:
        return None
    if scale_a.shape != (m, 1) or scale_b.shape != (n, 1):
        return None
    if scale_a.dtype != torch.float32 or scale_b.dtype != torch.float32:
        return None
    if not scale_a.is_contiguous() or not scale_b.is_contiguous():
        return None
    if a.device != b.device or scale_a.device != a.device or scale_b.device != a.device:
        return None

    cfg = select_small_m_config(m, n, k)
    if cfg is None:
        return None
    key = (m, n, k)
    if key in _FAILED_KEYS:
        return None
    try:
        return _run_config(a, b, scale_a, scale_b, m, n, k, cfg)
    except Exception as exc:  # noqa: BLE001
        _FAILED_KEYS.add(key)
        if key not in _FAILED_WARNED:
            _FAILED_WARNED.add(key)
            logger.warning(
                "W8A8 small-M Triton kernel failed for M=%d N=%d K=%d; "
                "falling back to lightop: %r",
                m,
                n,
                k,
                exc,
            )
        return None
