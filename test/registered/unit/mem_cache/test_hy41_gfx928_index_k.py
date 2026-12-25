import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa import hcu_int8_index_k_cache as cache
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestHy41IndexK(unittest.TestCase):
    def _resolve(self, arch, hy4_flash, page_size=cache.INDEX_K_PAGE_SIZE):
        with (
            patch.object(cache, "is_hcu", return_value=True),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName=arch),
            ),
        ):
            return cache.resolve_index_k_cache_mode(
                torch.bfloat16,
                page_size,
                cache.INDEX_K_HEAD_DIM,
                int8_enabled=True,
                hy4_flash=hy4_flash,
            )

    def test_gfx928_requires_the_flash_pool(self):
        self.assertEqual(
            self._resolve("gfx928:sramecc+", True), cache.IndexKCacheMode.INT8_SCALED
        )
        with self.assertRaises(ValueError):
            self._resolve("gfx928", False)
        with self.assertRaises(ValueError):
            self._resolve("gfx928", True, 1)

    def test_existing_architecture_restrictions(self):
        self.assertEqual(
            self._resolve("gfx936", False), cache.IndexKCacheMode.INT8_SCALED
        )
        with self.assertRaises(ValueError):
            self._resolve("gfx938", True)


if __name__ == "__main__":
    unittest.main()
