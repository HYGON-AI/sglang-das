import unittest

import torch
import torch.nn.functional as F

from sglang.srt.models.glm5_next import swiglu_clamped
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestVisionSwiGLU(unittest.TestCase):
    def test_omitted_limit_preserves_unclamped_activation(self):
        gate = torch.tensor([[-5.0, 4.0]])
        up = torch.tensor([[3.0, -4.0]])
        y = torch.cat((gate, up), dim=-1)
        torch.testing.assert_close(swiglu_clamped(y, None), F.silu(gate) * up)

    def test_finite_limit_clamps_gate_only_from_above(self):
        y = torch.tensor([[-5.0, 4.0, 3.0, -4.0]])
        expected = F.silu(torch.tensor([[-5.0, 2.0]])) * torch.tensor([[2.0, -2.0]])
        torch.testing.assert_close(swiglu_clamped(y, 2.0), expected)


if __name__ == "__main__":
    unittest.main()
