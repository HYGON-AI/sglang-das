# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 partial NeoX mRoPE for interleaved [11, 11, 10] positions on gfx946."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.rotary_triton import triton_mrope_fused
from sglang.kernels.ops.quantization.fp8_quantize import _store_per_token_fp8


@triton.jit
def _shb_qk_gemma_mrope(
    packed,
    out,
    qw,
    kw,
    cos_sin,
    positions,
    rows,
    pos_stride,
    NH: tl.constexpr,
    EPS: tl.constexpr,
    ROTATE: tl.constexpr,
):
    # One Q or K head per row. Q and K outputs occupy adjacent, dense
    # sections. V and the attention gate can stay in the producer's storage.
    pid = tl.program_id(0)
    is_k = pid >= rows * NH
    token = tl.where(is_k, pid - rows * NH, pid // NH)
    head = tl.where(is_k, NH, pid % NH)
    base = (token * (NH + 1) + head) * 512
    weight = tl.where(is_k, kw, qw)
    c = tl.arange(0, 256)
    x = tl.load(packed + base + c).to(tl.float32)
    w = tl.load(weight + c).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / 256 + EPS)
    norm = (x * inv * (w + 1.0)).to(tl.bfloat16)
    if not ROTATE:
        tl.store(out + pid * 256 + c, norm)
        return
    tl.store(out + pid * 256 + c, norm, mask=c >= 64)
    # Rotary prefix: recompute the first 64 normalized values to avoid a
    # cross-wave layout conversion. Most input reads hit the same cache line.
    j = tl.arange(0, 32)
    a = tl.load(packed + base + j).to(tl.float32)
    b = tl.load(packed + base + j + 32).to(tl.float32)
    aw = tl.load(weight + j).to(tl.float32)
    bw = tl.load(weight + j + 32).to(tl.float32)
    af = (a * inv * (aw + 1.0)).to(tl.bfloat16).to(tl.float32)
    bf = (b * inv * (bw + 1.0)).to(tl.bfloat16).to(tl.float32)
    axis = j % 3
    pos = tl.load(positions + token + axis * pos_stride)
    cs = pos * 64 + j
    co = tl.load(cos_sin + cs).to(tl.float32)
    si = tl.load(cos_sin + cs + 32).to(tl.float32)
    # Match the separate mRoPE kernel. Q keeps a's product FP32 until
    # addition. K rounds both products to BF16 before addition.
    ac = af * co
    asi = af * si
    ax = tl.where(is_k, ac.to(tl.bfloat16).to(tl.float32), ac)
    ay = tl.where(is_k, asi.to(tl.bfloat16).to(tl.float32), asi)
    ra = ax - (bf * si).to(tl.bfloat16).to(tl.float32)
    rb = (bf * co).to(tl.bfloat16).to(tl.float32) + ay
    tl.store(out + pid * 256 + j, ra)
    tl.store(out + pid * 256 + j + 32, rb)


@triton.jit
def _shb_strided_gate_fp8(x, gate, q, scale, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, WIDTH)
    offs = row * WIDTH + c
    xt = tl.load(x + offs).to(tl.float32)
    # gate is packed as [q0, gate0, q1, gate1, ..., k, v].
    g = tl.load(gate + row * (2 * WIDTH + 512) + (c // 256) * 512 + c % 256)
    _store_per_token_fp8(xt * tl.sigmoid(g.to(tl.float32)), q, scale, row, offs, True)


def shb_qk_mrope(packed, qw, kw, cache, positions, nh, eps):
    """Normalize packed [Q, gate, ..., K, V] and rotate the first 64 channels."""
    rows = packed.shape[0]
    # One pass wins on small batches. For large prefill use the dense
    # rotary pass after normalization, keeping both gate and V as views.
    rotate = rows <= 128
    qk = packed.new_empty((rows * (nh + 1), 256))
    _shb_qk_gemma_mrope[(rows * (nh + 1),)](
        packed,
        qk,
        qw,
        kw,
        cache,
        positions,
        rows,
        positions.stride(0),
        nh,
        eps,
        rotate,
        num_warps=4,
    )
    q = qk[: rows * nh].view(rows, nh * 256)
    k = qk[rows * nh :]
    v = packed[:, -256:]
    gate = packed[:, : nh * 512].view(rows, nh, 512)[:, :, 256:]
    if not rotate:
        triton_mrope_fused(
            q, k, cache, positions, [11, 11, 10], 256, 64, True, False, True, None
        )
    return q, k, v, gate


def shb_gate_fp8(x, gate):
    """Apply a gate view without making a dense copy of the gate tensor."""
    rows, width = x.shape
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = x.new_empty((rows, 1), dtype=torch.float32)
    _shb_strided_gate_fp8[(rows,)](x, gate, q, scale, width, num_warps=4)
    return q, scale
