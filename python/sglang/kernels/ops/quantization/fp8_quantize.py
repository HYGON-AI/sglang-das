# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_utils import fp8_dtype_to_triton

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language import BlockedLayout, SliceLayout
except ImportError:
    gluon = None


@triton.jit
def _fp8_quantize_kernel(
    x_ptr,
    out_ptr,
    scale_inv,
    M,
    x_row_stride,
    out_row_stride,
    N: tl.constexpr,
    FP8_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    m_idx = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_idx < M
    n_idx = tl.arange(0, N)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    x_off = m_idx[:, None] * x_row_stride + n_idx[None, :]
    x = tl.load(x_ptr + x_off, mask=m_mask[:, None])

    x_fp8 = (x.to(tl.float32) * scale_inv).to(FP8_DTYPE)
    x_fp8_bytes = x_fp8.to(tl.uint8, bitcast=True)

    out_off = m_idx[:, None] * out_row_stride + n_idx[None, :]
    tl.store(out_ptr + out_off, x_fp8_bytes, mask=m_mask[:, None])

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _flatten_to_2d(x: torch.Tensor):
    """Flatten leading dims onto the row stride; returns (M, N, row_stride).

    Accepts contiguous tensors and last-dim slice views (e.g.
    ``kv[..., qk_nope:]``) where leading dims still pack onto a uniform row
    stride.
    """
    assert x.stride(-1) == 1, f"expected stride-1 inner dim, got stride={x.stride(-1)}"
    N = x.shape[-1]
    if x.ndim == 1:
        return 1, N, N
    M = x.numel() // N
    row_stride = x.stride(-2)
    for d in range(x.ndim - 2):
        expected = x.shape[d + 1] * x.stride(d + 1)
        if x.stride(d) != expected:
            raise ValueError(
                f"cannot flatten dim {d}: stride={x.stride(d)} but expected "
                f"shape[{d+1}]*stride[{d+1}]={expected}. Tensor shape={tuple(x.shape)}, "
                f"stride={tuple(x.stride())}."
            )
    return M, N, row_stride


def fp8_quantize(
    x: torch.Tensor,
    scale_inv: float = 1.0,
    out: Optional[torch.Tensor] = None,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    enable_pdl: bool = False,
) -> torch.Tensor:
    """Cast a BF16/FP16 tensor to FP8 with an optional per-tensor scale.

    Computes ``out = saturate((x * scale_inv) -> fp8)`` element-wise. When
    ``scale_inv == 1.0`` the multiply is dropped at compile time (pure cast).

    Args:
        x: BF16 or FP16 tensor. Must have stride(-1) == 1; leading dims must
           pack uniformly onto the row stride (true for contiguous tensors and
           for last-dim slice views like ``kv[..., qk_nope:]``).
        scale_inv: scalar multiplier applied before the cast (i.e. ``1/scale``).
        out: optional pre-allocated FP8 output. Same shape as ``x``.
        fp8_dtype: ``torch.float8_e4m3fn`` (default) or ``torch.float8_e5m2``.
        enable_pdl: opt into Programmatic Dependent Launch (Hopper+).

    Returns:
        FP8 tensor with the same shape as ``x``.
    """
    assert x.dtype in (
        torch.bfloat16,
        torch.float16,
    ), f"fp8_quantize input must be bf16/fp16, got {x.dtype}"
    assert fp8_dtype in (torch.float8_e4m3fn, torch.float8_e5m2)

    M, N, x_row_stride = _flatten_to_2d(x)

    if out is None:
        out = torch.empty(x.shape, dtype=fp8_dtype, device=x.device)
    else:
        assert out.shape == x.shape and out.dtype == fp8_dtype
    out_M, _, out_row_stride = _flatten_to_2d(out)
    assert out_M == M

    fp8_dtype_const = fp8_dtype_to_triton(fp8_dtype)

    if M <= 2048:
        block_m = 4
    elif M <= 16384:
        block_m = 16
    else:
        block_m = 32
    num_warps = 4
    num_stages = 2

    grid = (triton.cdiv(M, block_m),)

    # launch_pdl is NVIDIA-only; the HIP backend rejects unknown kwargs.
    extra_kwargs = {"launch_pdl": True} if enable_pdl else {}

    _fp8_quantize_kernel[grid](
        x,
        out.view(torch.uint8),
        scale_inv,
        M,
        x_row_stride,
        out_row_stride,
        N=N,
        FP8_DTYPE=fp8_dtype_const,
        BLOCK_M=block_m,
        ENABLE_PDL=enable_pdl,
        num_warps=num_warps,
        num_stages=num_stages,
        **extra_kwargs,
    )
    return out


def supports_fused_fp8_quant(width: int, groups: int = 1) -> bool:
    # One program reduces a whole token. Keep the working set bounded and
    # require exact power-of-two tiles for both reductions.
    return (
        0 < width * groups <= 8192
        and width & (width - 1) == 0
        and groups & (groups - 1) == 0
    )


@triton.jit
def _store_per_token_fp8(
    values, output, scales, row, offsets, use_reciprocal: tl.constexpr
):
    # Match a separate quantizer reading the BF16 output of the preceding op.
    rounded = values.to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(rounded), axis=None)
    scale = amax * (1.0 / 448.0)
    if use_reciprocal:
        quantized = rounded * tl.div_rn(448.0, tl.where(amax == 0, 1.0, amax))
    else:
        quantized = tl.div_rn(rounded, tl.where(amax == 0, 1.0, scale))
    quantized = tl.minimum(tl.maximum(quantized, -448.0), 448.0)
    tl.store(scales + row, scale)
    tl.store(output + offsets, quantized.to(output.dtype.element_ty))


def supports_fused_rms_fp8(width: int) -> bool:
    # Only the residual + RMS kernel supports non-power-of-two width 3072.
    return width == 3072 or supports_fused_fp8_quant(width)


@triton.jit
def _add_rmsnorm_fp8_3072_kernel(
    x,
    residual,
    weight,
    output,
    scales,
    normalized,
    eps: tl.constexpr,
    weight_bias: tl.constexpr,
):
    # TP8 Qwen3.5-122B. Three 1K stripes share one row reduction and scale.
    row = tl.program_id(0)
    col = tl.arange(0, 1024)
    p = row * 3072 + col
    a = tl.load(x + p).to(tl.float32) + tl.load(residual + p).to(tl.float32)
    b = tl.load(x + p + 1024).to(tl.float32) + tl.load(residual + p + 1024).to(
        tl.float32
    )
    c = tl.load(x + p + 2048).to(tl.float32) + tl.load(residual + p + 2048).to(
        tl.float32
    )
    tl.store(residual + p, a.to(tl.bfloat16))
    tl.store(residual + p + 1024, b.to(tl.bfloat16))
    tl.store(residual + p + 2048, c.to(tl.bfloat16))
    rstd = 1.0 / tl.sqrt(tl.sum(a * a + b * b + c * c, axis=0) / 3072.0 + eps)
    u = (a * rstd * (weight_bias + tl.load(weight + col).to(tl.float32))).to(
        tl.bfloat16
    )
    v = (b * rstd * (weight_bias + tl.load(weight + col + 1024).to(tl.float32))).to(
        tl.bfloat16
    )
    w = (c * rstd * (weight_bias + tl.load(weight + col + 2048).to(tl.float32))).to(
        tl.bfloat16
    )
    if normalized is not None:
        tl.store(normalized + p, u)
        tl.store(normalized + p + 1024, v)
        tl.store(normalized + p + 2048, w)
    u32 = u.to(tl.float32)
    v32 = v.to(tl.float32)
    w32 = w.to(tl.float32)
    peak = tl.max(tl.maximum(tl.abs(u32), tl.maximum(tl.abs(v32), tl.abs(w32))), axis=0)
    # Match LightOp rounding at K=3072, including the FP8 halfway cases.
    scale = tl.div_rn(peak, 448.0)
    tl.store(scales + row, scale)
    multiplier = tl.div_rn(448.0, tl.where(peak == 0, 1.0, peak))
    qa, qb, qc = u32 * multiplier, v32 * multiplier, w32 * multiplier
    tl.store(
        output + p,
        tl.minimum(tl.maximum(qa, -448.0), 448.0).to(output.dtype.element_ty),
    )
    tl.store(
        output + p + 1024,
        tl.minimum(tl.maximum(qb, -448.0), 448.0).to(output.dtype.element_ty),
    )
    tl.store(
        output + p + 2048,
        tl.minimum(tl.maximum(qc, -448.0), 448.0).to(output.dtype.element_ty),
    )


@triton.jit
def _add_rmsnorm_fp8_kernel(
    x,
    residual,
    weight,
    output,
    scales,
    normalized,
    width: tl.constexpr,
    eps: tl.constexpr,
    weight_bias: tl.constexpr,
    use_reciprocal: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, width)
    offsets = row * width + cols
    total = tl.load(x + offsets).to(tl.float32) + tl.load(residual + offsets).to(
        tl.float32
    )
    tl.store(residual + offsets, total.to(tl.bfloat16))
    rstd = 1.0 / tl.sqrt(tl.sum(total * total, axis=0) / width + eps)
    values = total * rstd * (weight_bias + tl.load(weight + cols).to(tl.float32))
    if normalized is not None:
        tl.store(normalized + offsets, values.to(tl.bfloat16))
    _store_per_token_fp8(values, output, scales, row, offsets, use_reciprocal)


if gluon is not None:

    @gluon.jit
    def _add_rmsnorm_fp8_two_rows(
        x,
        residual,
        weight,
        output,
        scales,
        normalized,
        rows,
        width: gl.constexpr,
        eps: gl.constexpr,
        weight_bias: gl.constexpr,
        even: gl.constexpr,
    ):
        # gfx946: two waves cooperate on each row. Packing two rows in one
        # workgroup keeps reductions local to the waves that own each row.
        layout: gl.constexpr = BlockedLayout([1, 4], [1, 64], [2, 2], [1, 0])
        row = gl.program_id(0) * 2 + gl.arange(0, 2, layout=SliceLayout(1, layout))
        col = gl.arange(0, width, layout=SliceLayout(0, layout))
        offset = row[:, None] * width + col[None, :]
        if even:
            valid = None
            mask = None
            other = None
        else:
            valid = row < rows
            mask = valid[:, None]
            other = 0

        total = gl.load(x + offset, mask, other, cache_modifier=".cg").to(gl.float32)
        total += gl.load(residual + offset, mask, other, cache_modifier=".cg").to(
            gl.float32
        )
        gl.store(residual + offset, total.to(gl.bfloat16), mask, cache_modifier=".cs")

        rstd = 1.0 / gl.sqrt(gl.sum(total * total, 1) * (1.0 / width) + eps)
        gamma = weight_bias + gl.load(weight + col).to(gl.float32)
        rounded = (total * rstd[:, None] * gamma[None, :]).to(gl.bfloat16)
        if normalized is not None:
            gl.store(normalized + offset, rounded, mask)
        values = rounded.to(gl.float32)
        peak = gl.max(gl.abs(values), 1)
        quantized = values * gl.div_rn(448.0, peak)[:, None]
        quantized = gl.where(
            peak[:, None] == 0, values, gl.minimum(gl.maximum(quantized, -448.0), 448.0)
        )
        gl.store(scales + row, peak * (1.0 / 448.0), valid)
        gl.store(
            output + offset,
            quantized.to(output.dtype.element_ty),
            mask,
            cache_modifier=".cs",
        )


@triton.jit
def _sigmoid_mul_fp8_kernel(x, gate, output, scales, width: tl.constexpr):
    row = tl.program_id(0)
    offsets = row * width + tl.arange(0, width)
    values = tl.load(x + offsets).to(tl.float32)
    gate_values = tl.load(gate + offsets).to(tl.float32)
    _store_per_token_fp8(
        values * tl.sigmoid(gate_values), output, scales, row, offsets, True
    )


@triton.jit
def _rmsnorm_gated_fp8_kernel(
    x,
    gate,
    weight,
    output,
    scales,
    eps: tl.constexpr,
    groups: tl.constexpr,
    width: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, width)
    group = tl.arange(0, groups)
    offsets = (row * groups + group[:, None]) * width + cols[None, :]
    values = tl.load(x + offsets).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(values * values, axis=1) * (1.0 / width) + eps)
    gamma = tl.load(weight + cols).to(tl.float32)
    z = tl.load(gate + offsets).to(tl.float32)
    values = values * rstd[:, None] * gamma[None, :]
    values *= z * tl.sigmoid(z)
    _store_per_token_fp8(values, output, scales, row, offsets, True)


def _per_token_fp8_output(x: torch.Tensor, operand: torch.Tensor, weight=None):
    rows, width = x.shape[0], x.shape[-1]
    groups = x.shape[1] if x.ndim == 3 else 1
    supported = (
        supports_fused_rms_fp8(width)
        if x.ndim == 2 and weight is not None
        else supports_fused_fp8_quant(width, groups)
    )
    if (
        not supported
        or x.shape != operand.shape
        or (weight is not None and weight.shape != (width,))
        or not x.is_cuda
        or any(
            t.dtype != torch.bfloat16 or t.device != x.device or not t.is_contiguous()
            for t in (x, operand, weight)
            if t is not None
        )
    ):
        raise ValueError("Expected compatible contiguous BF16 tensors on one device")
    output = x.new_empty((rows, groups * width), dtype=torch.float8_e4m3fn)
    scales = x.new_empty((rows, 1), dtype=torch.float32)
    return output, scales


def fused_add_rmsnorm_fp8(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    weight_bias: float = 0.0,
    normalized: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update the residual in place and quantize RMSNorm(x + residual).

    If supplied, normalized receives the BF16 input to the quantizer for
    consumers such as the router or the GDN BA projection.
    """
    if normalized is not None and (
        normalized.shape != x.shape
        or normalized.device != x.device
        or normalized.dtype != torch.bfloat16
        or not normalized.is_contiguous()
    ):
        raise ValueError("Expected a contiguous BF16 output matching x")
    rows, width = x.shape
    output, scales = _per_token_fp8_output(x, residual, weight)
    if rows == 0:
        return output, scales
    if width == 3072:
        _add_rmsnorm_fp8_3072_kernel[(rows,)](
            x,
            residual,
            weight,
            output,
            scales,
            normalized,
            eps,
            weight_bias,
            num_warps=4 if rows < 512 else 2,
        )
        return output, scales
    if gluon is not None and rows >= 4096 and 512 <= width <= 4096:
        from sglang.srt.utils import is_gfx946

        if is_gfx946(x.device):
            _add_rmsnorm_fp8_two_rows[(triton.cdiv(rows, 2),)](
                x,
                residual,
                weight,
                output,
                scales,
                normalized,
                rows,
                width,
                eps,
                weight_bias,
                even=rows % 2 == 0,
                num_warps=4,
            )
            return output, scales
    _add_rmsnorm_fp8_kernel[(rows,)](
        x,
        residual,
        weight,
        output,
        scales,
        normalized,
        width,
        eps,
        weight_bias,
        rows > 16,
        num_warps=4,
    )
    return output, scales


def fused_sigmoid_mul_fp8(
    x: torch.Tensor,
    gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize x * sigmoid(gate) with one E4M3FN scale per token."""
    rows, width = x.shape
    output, scales = _per_token_fp8_output(x, gate)
    if rows:
        _sigmoid_mul_fp8_kernel[(rows,)](
            x, gate, output, scales, width, num_warps=4 if rows > 16 else 8
        )
    return output, scales


def fused_rmsnorm_gated_fp8(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RMSNorm and SiLU gating per head, then quantize across all heads."""
    rows, heads, width = x.shape
    output, scales = _per_token_fp8_output(x, gate, weight)
    if rows:
        num_warps = 8 if rows <= 64 else 2 if rows >= 4096 else 4
        _rmsnorm_gated_fp8_kernel[(rows,)](
            x, gate, weight, output, scales, eps, heads, width, num_warps=num_warps
        )
    return output, scales
