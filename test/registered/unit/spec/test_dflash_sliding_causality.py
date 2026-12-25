import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.models import dflash
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDFlashCausality(unittest.TestCase):
    def test_sliding_default_never_overrides_explicit_causality(self):
        non_causal = {"sliding_window_non_causal": True}
        decoder = AttentionType.DECODER
        encoder = AttentionType.ENCODER_ONLY
        cases = [
            ({}, None, decoder),
            (non_causal, None, encoder),
            ({"dflash_config": non_causal}, None, encoder),
            (
                {"sliding_window_non_causal": False, "dflash_config": non_causal},
                None,
                decoder,
            ),
            (non_causal, True, decoder),
            ({}, False, encoder),
        ]
        with (
            patch.object(
                dflash,
                "get_dflash_layer_types",
                return_value=["sliding_attention", "full_attention"],
            ),
            patch.object(
                dflash, "get_dflash_attention_sliding_window_size", return_value=128
            ),
        ):
            for flags, causal, expected in cases:
                with self.subTest(flags=flags, causal=causal):
                    config = SimpleNamespace(
                        **flags,
                        get_text_config=lambda: SimpleNamespace(is_causal=causal),
                    )
                    self.assertEqual(
                        dflash._get_dflash_layer_attention_params(config, 0),
                        (128, expected),
                    )
                    self.assertEqual(
                        dflash._get_dflash_layer_attention_params(config, 1),
                        (-1, decoder if causal else encoder),
                    )


if __name__ == "__main__":
    unittest.main()
