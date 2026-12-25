import unittest

from sglang.srt.layers.moe.topk import _needs_lightop_topk_fallback
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestLightOpGate(unittest.TestCase):
    def test_hy41_uses_the_generic_router(self):
        self.assertTrue(_needs_lightop_topk_fallback(512, 1, 16))

    def test_supported_single_group_routes_keep_lightop(self):
        for experts, top_k in ((512, 7), (512, 8), (512, 14), (512, 22), (896, 16)):
            with self.subTest(experts=experts, top_k=top_k):
                self.assertFalse(_needs_lightop_topk_fallback(experts, 1, top_k))


if __name__ == "__main__":
    unittest.main()
