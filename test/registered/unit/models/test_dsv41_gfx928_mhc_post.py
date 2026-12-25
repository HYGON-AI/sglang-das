import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.models.deepseek_common.amd import deepseek_v4_hip as hip

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestMHCPost(unittest.TestCase):
    def _run(self, arch, rows, width=5120, mult=4):
        x = torch.empty((rows, width))
        residual = torch.empty((rows, mult, width))
        with (
            patch.object(hip, "_is_hcu", True),
            patch.object(hip, "_is_gfx95_supported", False),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName=arch),
            ),
            patch.object(hip, "mhc_post_split_h", return_value=residual) as split,
        ):
            result = hip.hc_post(SimpleNamespace(mult=mult), x, residual, None, None)
            return result, split

    def test_gfx928_split_and_empty_batch(self):
        result, split = self._run("gfx928:xnack-", 3)
        self.assertEqual(result.shape, (3, 4, 5120))
        self.assertEqual(split.call_args.kwargs["block_size"], 1024)
        result, split = self._run("gfx928", 0)
        self.assertEqual(result.shape, (0, 4, 5120))
        split.assert_not_called()

    def test_other_shapes_and_devices_do_not_select_split(self):
        for args in (("gfx936", 3), ("gfx928", 3, 4096), ("gfx928", 3, 5120, 2)):
            result, split = self._run(*args)
            self.assertIsNone(result)
            split.assert_not_called()


if __name__ == "__main__":
    unittest.main()
