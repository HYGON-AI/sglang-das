"""Interleaved M-RoPE Triton kernel, migrated from
``sglang.srt.layers.rotary_embedding.mrope`` (RFC #29630, Phase 2.5).
"""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _interleaved_masks(lane, h_section, w_section):
    use_h = (lane % 3 == 1) & (lane < h_section * 3)
    use_w = (lane % 3 == 2) & (lane < w_section * 3)
    return use_h, use_w


@triton.jit
def apply_interleaved_rope_kernel(
    x_ptr,
    out_ptr,
    S: tl.constexpr,
    D: tl.constexpr,
    stride_x_m,
    stride_x_s,
    stride_out_s,
    section_1_end,
    section_2_end,
    BLOCK_S: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    start_s = tl.program_id(0) * BLOCK_S
    s_offsets = start_s + tl.arange(0, BLOCK_S)

    dim_offset = tl.program_id(1) * BLOCK_SIZE
    dim_indices = dim_offset + tl.arange(0, BLOCK_SIZE)

    mask_s = s_offsets < S
    mask_d = dim_indices < D
    mask = mask_s[:, None] & mask_d[None, :]

    val_ptr = (
        x_ptr + 0 * stride_x_m + s_offsets[:, None] * stride_x_s + dim_indices[None, :]
    )
    val = tl.load(val_ptr, mask=mask, other=0.0)

    cond_a, cond_b = _interleaved_masks(
        dim_indices[None, :], section_1_end, section_2_end
    )
    val_a_ptr = (
        x_ptr + 1 * stride_x_m + s_offsets[:, None] * stride_x_s + dim_indices[None, :]
    )
    val_a = tl.load(val_a_ptr, mask=mask & cond_a, other=0.0)

    val_b_ptr = (
        x_ptr + 2 * stride_x_m + s_offsets[:, None] * stride_x_s + dim_indices[None, :]
    )
    val_b = tl.load(val_b_ptr, mask=mask & cond_b, other=0.0)

    val = tl.where(cond_a, val_a, val)
    val = tl.where(cond_b, val_b, val)

    out_ptr = out_ptr + s_offsets[:, None] * stride_out_s + dim_indices[None, :]
    tl.store(out_ptr, val, mask=mask)


def apply_interleaved_rope_triton(x: torch.Tensor, mrope_section: list) -> torch.Tensor:
    x = x.contiguous()
    M, S, D = x.shape

    out = torch.empty((S, D), dtype=x.dtype, device=x.device)

    BLOCK_S = 64
    BLOCK_SIZE = 128

    grid = (triton.cdiv(S, BLOCK_S), triton.cdiv(D, BLOCK_SIZE))

    section_1_end = mrope_section[1]
    section_2_end = mrope_section[2]

    apply_interleaved_rope_kernel[grid](
        x,
        out,
        S,
        D,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        section_1_end,
        section_2_end,
        BLOCK_S=BLOCK_S,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return out


@triton.jit
def _saturate_e4m3(x):
    return tl.where(x != x, x, tl.maximum(-448.0, tl.minimum(448.0, x)))


@triton.jit
def _fused_qk_norm_mrope(
    QKV,
    Q_WEIGHT,
    K_WEIGHT,
    COS_SIN,
    POSITIONS,
    Q,
    K,
    V,
    SLOTS,
    CACHE_SIZE,
    POS_STRIDE,
    EPS: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    H_SECTION: tl.constexpr,
    W_SECTION: tl.constexpr,
    HEADS_PER_BLOCK: tl.constexpr,
    STORE_FP8: tl.constexpr,
):
    HALF: tl.constexpr = HEAD_DIM // 2
    Q_SIZE: tl.constexpr = Q_HEADS * HEAD_DIM
    KV_SIZE: tl.constexpr = KV_HEADS * HEAD_DIM
    token = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    head = block * HEADS_PER_BLOCK + tl.arange(0, HEADS_PER_BLOCK)
    lane = tl.arange(0, HALF)

    t = tl.load(POSITIONS + token)
    h = tl.load(POSITIONS + POS_STRIDE + token)
    w = tl.load(POSITIONS + 2 * POS_STRIDE + token)
    use_h, use_w = _interleaved_masks(lane, H_SECTION, W_SECTION)
    pos = tl.where(use_h, h, tl.where(use_w, w, t)).to(tl.int64)
    c = tl.load(COS_SIN + pos * HEAD_DIM + lane)
    s = tl.load(COS_SIN + pos * HEAD_DIM + lane + HALF)

    offset = token * (Q_SIZE + 2 * KV_SIZE) + head[:, None] * HEAD_DIM + lane[None, :]
    a = tl.load(QKV + offset).to(tl.float32)
    b = tl.load(QKV + offset + HALF).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a + b * b, axis=1) * (1.0 / HEAD_DIM) + EPS)
    if block < Q_HEADS // HEADS_PER_BLOCK:
        weight = Q_WEIGHT
    else:
        weight = K_WEIGHT
    w_a = tl.load(weight + lane).to(tl.float32)
    w_b = tl.load(weight + lane + HALF).to(tl.float32)
    # Match the BF16 intermediates of the separate norm and rotation.
    a = (a * inv[:, None] * w_a[None, :]).to(tl.bfloat16)
    b = (b * inv[:, None] * w_b[None, :]).to(tl.bfloat16)
    left = (a * c[None, :] - b * s[None, :]).to(tl.bfloat16)
    right = (b * c[None, :] + a * s[None, :]).to(tl.bfloat16)

    if block < Q_HEADS // HEADS_PER_BLOCK:
        dst = token * Q_SIZE + head[:, None] * HEAD_DIM + lane[None, :]
        tl.store(Q + dst, left)
        tl.store(Q + dst + HALF, right)
    else:
        kv_offset = (head[:, None] - Q_HEADS) * HEAD_DIM + lane[None, :]
        if STORE_FP8:
            # Locations are physical token slots. Slot zero is graph padding.
            slot = tl.load(SLOTS + token).to(tl.int64)
            valid = (0 < slot) & (slot < CACHE_SIZE)
            dst = slot * KV_SIZE + kv_offset
            v0 = tl.load(QKV + offset + KV_SIZE).to(tl.float32)
            v1 = tl.load(QKV + offset + KV_SIZE + HALF).to(tl.float32)
            tl.store(K + dst, _saturate_e4m3(left.to(tl.float32)), valid)
            tl.store(K + dst + HALF, _saturate_e4m3(right.to(tl.float32)), valid)
            tl.store(V + dst, _saturate_e4m3(v0), valid)
            tl.store(V + dst + HALF, _saturate_e4m3(v1), valid)
        else:
            dst = token * KV_SIZE + kv_offset
            tl.store(K + dst, left)
            tl.store(K + dst + HALF, right)


def _supports_fused_qk_norm_mrope(head_dim: int, mrope_section) -> bool:
    # Each program processes both halves of one or more complete heads.
    return (
        2 <= head_dim <= 256
        and head_dim & (head_dim - 1) == 0
        and mrope_section is not None
        and len(mrope_section) == 3
        and min(mrope_section) >= 0
        and sum(mrope_section) == head_dim // 2
    )


def try_fused_qk_norm_mrope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    *,
    num_heads: int,
    num_kv_heads: int,
    mrope_section: list[int],
    kv_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None:
    """Normalize packed BF16 Q/K and apply full, interleaved NeoX mRoPE.

    With (K, V, slots), store unit-scale E4M3FN KV in token-major order and
    return (Q, None, None) so attention skips its own cache write.
    Return None for inputs requiring the unfused implementation.
    """
    head_dim = q_weight.numel()
    if (
        min(num_heads, num_kv_heads) <= 0
        or not _supports_fused_qk_norm_mrope(head_dim, mrope_section)
        or not qkv.is_cuda
        or qkv.ndim != 2
        or qkv.shape[0] == 0
        or qkv.shape[1] != (num_heads + 2 * num_kv_heads) * head_dim
        or qkv.dtype != torch.bfloat16
        or q_weight.shape != (head_dim,)
        or k_weight.shape != q_weight.shape
        or q_weight.dtype != k_weight.dtype
        or q_weight.dtype not in (torch.bfloat16, torch.float32)
        or cos_sin.dtype != qkv.dtype
        or cos_sin.shape[1:] != (head_dim,)
        or any(
            t.device != qkv.device or not t.is_contiguous()
            for t in (qkv, q_weight, k_weight, cos_sin)
        )
        or positions.shape != (3, qkv.shape[0])
        or positions.stride(-1) != 1
        or positions.device != qkv.device
        or positions.dtype not in (torch.int32, torch.int64)
    ):
        return None
    tokens = qkv.shape[0]
    if kv_cache is not None:
        k, v, slots = kv_cache
        if (
            slots.shape != (tokens,)
            or slots.dtype not in (torch.int32, torch.int64)
            or k.shape != v.shape
            or k.shape[1:] != (num_kv_heads, head_dim)
            or k.dtype != torch.float8_e4m3fn
            or v.dtype != k.dtype
            or any(
                t.device != qkv.device or not t.is_contiguous() for t in (k, v, slots)
            )
        ):
            kv_cache = None
    store_fp8 = kv_cache is not None
    q = qkv.new_empty(
        (tokens, num_heads * head_dim),
        dtype=torch.float8_e4m3fn if store_fp8 else qkv.dtype,
    )
    if not store_fp8:
        k = qkv.new_empty((tokens, num_kv_heads * head_dim))
        v = slots = None

    # A block must never straddle the boundary between Q heads and K heads.
    block = math.gcd(num_heads, num_kv_heads, 4 if store_fp8 and tokens <= 2048 else 8)
    _fused_qk_norm_mrope[(tokens, (num_heads + num_kv_heads) // block)](
        qkv,
        q_weight,
        k_weight,
        cos_sin,
        positions,
        q,
        k,
        v,
        slots,
        k.shape[0],
        positions.stride(0),
        eps,
        num_heads,
        num_kv_heads,
        head_dim,
        mrope_section[1],
        mrope_section[2],
        block,
        store_fp8,
        num_warps=2 if store_fp8 else 4,
    )
    if store_fp8:
        return q, None, None
    return q, k, qkv[:, (num_heads + num_kv_heads) * head_dim :]
