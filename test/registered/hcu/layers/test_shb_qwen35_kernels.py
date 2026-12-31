# SPDX-License-Identifier: Apache-2.0
"""Numerical tests for the gfx946 Qwen3.5 fast paths."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_hcu_ci

register_hcu_ci(est_time=60, suite="stage-b-test-1-hcu-small")


class TestShbQwen35Kernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.utils import is_gfx946

        if not torch.cuda.is_available() or not is_gfx946():
            raise unittest.SkipTest("Requires gfx946")

    def test_gemma_rms_side_output(self):
        from sglang.kernels.ops.quantization.fp8_quantize import fused_add_rmsnorm_fp8

        torch.manual_seed(0)
        for rows, width in ((8, 2048), (17, 3072), (4097, 2048)):
            with self.subTest(rows=rows, width=width):
                x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
                residual = torch.randn_like(x)
                residual[0] = -x[0]
                weight = torch.randn_like(x[0])
                norm = torch.empty_like(x)
                total = x.float() + residual.float()
                expected = total * torch.rsqrt(
                    total.square().mean(-1, keepdim=True) + 1e-6
                )
                expected *= 1.0 + weight.float()
                q, scales = fused_add_rmsnorm_fp8(
                    x, residual, weight, 1e-6, weight_bias=1.0, normalized=norm
                )
                torch.testing.assert_close(residual, total.bfloat16(), rtol=0, atol=0)
                torch.testing.assert_close(norm.float(), expected, rtol=0.01, atol=1e-5)
                torch.testing.assert_close(
                    scales, norm.float().abs().amax(-1, keepdim=True) / 448
                )
                torch.testing.assert_close(
                    q.float() * scales, norm.float(), rtol=0.07, atol=0.001
                )

    def test_partial_mrope_and_gate_views(self):
        from sglang.kernels.ops.attention.shb_qk_mrope import shb_gate_fp8, shb_qk_mrope

        # Three different rotations expose a wrong interleaving or K/V offset.
        for rows, heads in ((16, 8), (129, 4)):
            with self.subTest(rows=rows, heads=heads):
                packed = torch.ones(
                    rows, heads + 1, 512, dtype=torch.bfloat16, device="cuda"
                )
                packed[:, :, 32:64] = -1
                packed[:, :, 256:] = 2
                packed[:, -1, 256:] = 3
                weight = packed.new_zeros(256)
                cache = packed.new_tensor([[1, 0], [0, 1], [-1, 0]]).repeat_interleave(
                    32, dim=1
                )
                pos = torch.arange(3, device="cuda")[:, None].repeat(1, rows)
                q, k, v, gate = shb_qk_mrope(
                    packed.flatten(1), weight, weight, cache, pos, heads, 1e-6
                )
                axis = torch.arange(32, device="cuda") % 3
                ref = packed.new_ones(256)
                ref[:32] = cache[axis, 0] + cache[axis, 32]
                ref[32:64] = cache[axis, 32] - cache[axis, 0]
                for part in (q.view(rows, heads, 256), k):
                    torch.testing.assert_close(part, ref.expand_as(part))
                torch.testing.assert_close(v, packed[:, -1, 256:])
                torch.testing.assert_close(gate, packed[:, :-1, 256:])
                quant, scale = shb_gate_fp8(torch.ones_like(q), gate)
                torch.testing.assert_close(
                    quant.float() * scale,
                    gate.flatten(1).float().sigmoid(),
                    atol=0.004,
                    rtol=0,
                )

    def test_sharded_greedy_matches_full_vocab(self):
        from sglang.kernels.ops.sampling.shb_argmax import (
            shb_gather_top1,
            shb_greedy_argmax,
        )

        logits = torch.full((5, 248320), -torch.inf, device="cuda")
        logits[0, 9] = logits[0, -1] = torch.inf
        logits[1, 31_040] = logits[1, -3] = torch.nan
        logits[2, 100], logits[2, -2] = -0.0, 0.0
        logits[3, -1] = -3
        expected = logits.cpu().argmax(-1).cuda()
        torch.testing.assert_close(shb_greedy_argmax(logits), expected)
        for tp in (2, 4, 8):
            # Emulate ranks on one HCU. The final rank sees every candidate.
            pairs = []

            def gather(dst, src):
                pairs.append(src)
                dst.zero_()
                dst[: len(pairs) * len(src)].copy_(torch.cat(pairs))

            group = SimpleNamespace(world_size=tp, all_gather_into_tensor=gather)
            for rank, shard in enumerate(logits.chunk(tp, dim=-1)):
                group.rank_in_group = rank
                ids = shb_gather_top1(shard.bfloat16().contiguous(), group)
            torch.testing.assert_close(ids, expected)


if __name__ == "__main__":
    unittest.main()
