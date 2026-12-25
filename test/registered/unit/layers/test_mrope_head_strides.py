import unittest

import torch

from sglang.kernels.ops.attention.rotary_triton import _mrope_head_layout
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestMropeHeadStrides(unittest.TestCase):
    def test_sliced_mla_heads_have_independent_strides(self):
        query = torch.empty(2, 8, 192)[..., -64:]
        key = torch.empty(2, 2, 128)[..., -64:]
        self.assertEqual(_mrope_head_layout(query, 64), (8, 192))
        self.assertEqual(_mrope_head_layout(key, 64), (2, 128))

    def test_legacy_flattened_and_contiguous_heads(self):
        x = torch.empty(2, 8, 64)
        for view in (x, x.flatten(1)):
            self.assertEqual(_mrope_head_layout(view, 64), (8, 64))

    def test_unsupported_layouts_are_not_silently_addressed(self):
        for view in (torch.empty(3, 65), torch.empty(2, 3, 128)[..., ::2]):
            with self.assertRaises(ValueError):
                _mrope_head_layout(view, 64)


if __name__ == "__main__":
    unittest.main()
