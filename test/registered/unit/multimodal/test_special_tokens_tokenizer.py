import unittest
from types import SimpleNamespace

from sglang.srt.multimodal.processors.base_processor import MultimodalSpecialTokens
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestSpecialTokensTokenizer(unittest.TestCase):
    def test_bare_and_wrapped_tokenizers_resolve_the_same_image_id(self):
        tokenizer = SimpleNamespace(
            convert_ids_to_tokens=lambda ids: [f"<image_{i}>" for i in ids]
        )
        for processor in (tokenizer, SimpleNamespace(tokenizer=tokenizer)):
            with self.subTest(processor=processor):
                tokens = MultimodalSpecialTokens(image_token_id=42)
                tokens.convert_to_strs(processor)
                self.assertEqual(tokens.image_token, "<image_42>")

    def test_literal_and_missing_tokens_do_not_need_a_processor(self):
        tokens = MultimodalSpecialTokens()
        self.assertIsNone(tokens.convert_to_str(None, None))
        self.assertEqual(tokens.convert_to_str("<image>", None), "<image>")


if __name__ == "__main__":
    unittest.main()
