"""Accuracy and fallback tests for the HCU small-M W8A8 Triton GEMM path."""

import os
import unittest
from unittest import mock

import torch

from sglang.srt.layers.quantization.w8a8_small_m import (
    select_small_m_config,
    triton_w8a8_small_mm,
)
from sglang.test.ci.ci_register import register_hcu_ci
from sglang.test.test_utils import CustomTestCase

register_hcu_ci(est_time=60, suite="stage-b-test-1-hcu-small")


class TestW8A8SmallMTriton(CustomTestCase):
    def test_env_switch_defaults_off(self):
        from sglang.srt.environ import envs

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_USE_TRITON_W8A8_SMALL_M", None)
            self.assertFalse(envs.SGLANG_USE_TRITON_W8A8_SMALL_M.get())

    def test_dispatch_table(self):
        # Early bucket: all tuned shapes at M <= 20.
        self.assertIsNotNone(select_small_m_config(6, 1280, 5120))
        self.assertIsNotNone(select_small_m_config(20, 4608, 5120))
        # Mid bucket: wq_a / shared_gate_up excluded, others kept up to M=32.
        self.assertIsNone(select_small_m_config(21, 1280, 5120))
        self.assertIsNone(select_small_m_config(24, 4608, 5120))
        self.assertIsNotNone(select_small_m_config(21, 5120, 8192))
        self.assertIsNotNone(select_small_m_config(32, 5120, 2304))
        # Out of M window or untuned shape.
        self.assertIsNone(select_small_m_config(33, 5120, 8192))
        self.assertIsNone(select_small_m_config(18, 5120, 5120))

    @unittest.skipUnless(torch.cuda.is_available(), "requires HCU/CUDA device")
    def test_numeric_against_lightop(self):
        from lightop import gemm_ops as quant_ops

        torch.manual_seed(0)
        cases = [
            (6, 1280, 5120),
            (18, 512, 5120),
            (18, 4608, 5120),
            (18, 5120, 2304),
            (24, 32768, 1280),
            (24, 5120, 8192),
            (24, 5120, 2304),
            (24, 4096, 1280),
        ]
        for m, n, k in cases:
            with self.subTest(m=m, n=n, k=k):
                a = torch.randint(-127, 127, (m, k), dtype=torch.int8, device="cuda")
                w_nk = torch.randint(-127, 127, (n, k), dtype=torch.int8, device="cuda")
                b = w_nk.t()
                sa = torch.rand(m, 1, dtype=torch.float32, device="cuda") * 0.01
                sb = torch.rand(n, 1, dtype=torch.float32, device="cuda") * 0.01
                ref = quant_ops.triton_scaled_mm(
                    a, b, sa, sb, out_dtype=torch.bfloat16, bias=None
                )
                got = triton_w8a8_small_mm(
                    a, b, sa, sb, out_dtype=torch.bfloat16, bias=None
                )
                self.assertIsNotNone(got)
                self.assertEqual(got.shape, (m, n))
                self.assertEqual(got.dtype, torch.bfloat16)
                max_diff = (ref.float() - got.float()).abs().max().item()
                max_ref = ref.float().abs().max().item() + 1e-6
                self.assertLess(max_diff / max_ref, 5e-3)

    @unittest.skipUnless(torch.cuda.is_available(), "requires HCU/CUDA device")
    def test_fallback_guards(self):
        m, n, k = 8, 512, 5120
        a = torch.randint(-127, 127, (m, k), dtype=torch.int8, device="cuda")
        b = torch.randint(-127, 127, (n, k), dtype=torch.int8, device="cuda").t()
        sa = torch.rand(m, 1, dtype=torch.float32, device="cuda") * 0.01
        sb = torch.rand(n, 1, dtype=torch.float32, device="cuda") * 0.01

        self.assertIsNotNone(
            triton_w8a8_small_mm(a, b, sa, sb, out_dtype=torch.bfloat16)
        )
        # bias / dtype / M window / scale dtype / layout / untuned shape.
        self.assertIsNone(
            triton_w8a8_small_mm(
                a,
                b,
                sa,
                sb,
                out_dtype=torch.bfloat16,
                bias=torch.zeros(n, dtype=torch.bfloat16, device="cuda"),
            )
        )
        self.assertIsNone(
            triton_w8a8_small_mm(a, b, sa, sb, out_dtype=torch.float16)
        )
        a33 = torch.randint(-127, 127, (33, k), dtype=torch.int8, device="cuda")
        sa33 = torch.rand(33, 1, dtype=torch.float32, device="cuda") * 0.01
        self.assertIsNone(
            triton_w8a8_small_mm(a33, b, sa33, sb, out_dtype=torch.bfloat16)
        )
        self.assertIsNone(
            triton_w8a8_small_mm(
                a, b, sa.half(), sb, out_dtype=torch.bfloat16
            )
        )
        a_noncontig = torch.randint(
            -127, 127, (k, m), dtype=torch.int8, device="cuda"
        ).t()
        self.assertIsNone(
            triton_w8a8_small_mm(a_noncontig, b, sa, sb, out_dtype=torch.bfloat16)
        )
        self.assertIsNone(
            triton_w8a8_small_mm(
                a, b, sa, sb[:256].contiguous(), out_dtype=torch.bfloat16
            )
        )


if __name__ == "__main__":
    unittest.main()
