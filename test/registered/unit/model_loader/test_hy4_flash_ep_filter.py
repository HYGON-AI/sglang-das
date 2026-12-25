import unittest
from types import SimpleNamespace

from sglang.srt.model_loader.weight_utils import (
    _local_expert_key,
    hy4_flash_expert_range,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestHy4FlashEPFilter(unittest.TestCase):
    def setUp(self):
        self.moe = SimpleNamespace(
            enable_eplb=False,
            ep_num_redundant_experts=0,
            init_expert_location="trivial",
        )

    def test_rank_boundaries_and_shared_tensors(self):
        ids = hy4_flash_expert_range(512, 8, 3, self.moe)
        for expert in range(512):
            name = f"model.layers.1.mlp.experts.{expert}.up_proj.weight_scale"
            self.assertEqual(_local_expert_key(name, ids), 192 <= expert < 256)
        for name in (
            "mlp.shared_experts.down_proj.weight",
            "x.mlp.experts.w13_weight",
            "x.self_attn.weight",
        ):
            self.assertTrue(_local_expert_key(name, ids))

    def test_unknown_placement_cannot_discard_weights(self):
        for size in (1, 3):
            self.assertIsNone(hy4_flash_expert_range(512, size, 0, self.moe))
        for key, value in (
            ("enable_eplb", True),
            ("ep_num_redundant_experts", 4),
            ("init_expert_location", "custom"),
        ):
            with self.subTest(key=key):
                moe = SimpleNamespace(**(vars(self.moe) | {key: value}))
                self.assertIsNone(hy4_flash_expert_range(512, 8, 0, moe))
        self.assertTrue(
            _local_expert_key("model.mlp.experts.64.down_proj.weight", None)
        )


if __name__ == "__main__":
    unittest.main()
