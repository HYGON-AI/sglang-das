"""Ordered small-batch HC mix for the Qwen3.8-Flash HIP opt-in."""

import torch
import triton
import triton.language as tl

from sglang.srt.layers.hyperconnection import GatedResidual


@triton.jit
def _down(x, weight, tmp, rows, K: tl.constexpr, R: tl.constexpr):
    # One owner per output tile. K is divisible by 256, rank by 16.
    m = tl.arange(0, 16)
    n = tl.program_id(0) * 16 + tl.arange(0, 16)
    acc = tl.zeros((16, 16), tl.float32)
    for base in range(0, K, 256):
        k = base + tl.arange(0, 256)
        a = tl.load(x + m[:, None] * K + k[None, :], m[:, None] < rows, 0.0)
        b = tl.load(weight + n[:, None] * K + k[None, :])
        acc += tl.dot(a, tl.trans(b))
    a = acc * 0.25
    tl.store(tmp + m[:, None] * R + n[None, :], a * tl.sigmoid(a))


@triton.jit
def _up(x, weight, tmp, out, rows, HS: tl.constexpr, R: tl.constexpr):
    m = tl.arange(0, 16)
    j = tl.program_id(0) * 16 + tl.arange(0, 16)
    cols = tl.arange(0, 4)[:, None] * HS + j[None, :]
    n = tl.reshape(cols, (64,))
    acc = tl.zeros((16, 64), tl.float32)
    for base in range(0, R, 64):
        r = base + tl.arange(0, 64)
        a = tl.load(tmp + m[:, None] * R + r[None, :])
        b = tl.load(weight + n[:, None] * R + r[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    gate = tl.reshape(tl.sigmoid(acc), (16, 4, 16))
    group = tl.load(
        x + m[:, None, None] * (4 * HS) + cols[None, :, :], m[:, None, None] < rows, 0.0
    )
    mixed = tl.sum(gate * group.to(tl.float32), axis=1) * 0.25
    tl.store(out + m[:, None] * HS + j[None, :], mixed, m[:, None] < rows)


class Qwen38GatedResidual(GatedResidual):
    @staticmethod
    def _fused_mix(x, down, up, hc, hs):
        # GatedResidual.mix has already checked rows, dtype and contiguity.
        assert (hc, hs, down.shape[0]) == (4, 2560, 320)
        rows, k = x.shape
        tmp = x.new_empty((16, 320))
        out = x.new_empty((rows, hs))
        _down[(20,)](x, down, tmp, rows, k, 320)
        _up[(hs // 16,)](x, up, tmp, out, rows, hs, 320)
        return out
