import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4 import lightop_indexer as kernels

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestPagedSchedule(unittest.TestCase):
    def test_gfx928_bypasses_unsupported_planner(self):
        with (
            patch.object(kernels, "_is_hcu", True),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName="gfx928:xnack-"),
            ),
            patch.object(kernels, "_lightop_modules") as planner,
        ):
            self.assertIsNone(kernels.get_paged_mqa_logits_schedule(torch.tensor([1])))
            planner.assert_not_called()

    def test_gfx936_keeps_native_metadata(self):
        lens = torch.tensor([64], dtype=torch.int32)
        with (
            patch.object(kernels, "_is_hcu", True),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName="gfx936"),
            ),
            patch.object(kernels, "_num_cus", return_value=8),
            patch.object(kernels, "_lightop_modules") as modules,
        ):
            op = modules.return_value.op
            modules.return_value = (op, None)
            self.assertIs(
                kernels.get_paged_mqa_logits_schedule(lens),
                op.get_paged_mqa_logits_fp4_metadata.return_value,
            )
            op.get_paged_mqa_logits_fp4_metadata.assert_called_once()


if __name__ == "__main__":
    unittest.main()
