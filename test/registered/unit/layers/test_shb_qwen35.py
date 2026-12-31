# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for gfx946 dispatch, state layout and graph replay."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.layers.attention.linear.kernels.gdn_hcu import (
    HcuLinearGDNKernel,
    supports_gdn_state_pool,
)
from sglang.srt.sampling.shb_tp_top1 import (
    can_use_top1,
    replay_top1,
    supports_sharded_top1,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestHcuLinearGDN(unittest.TestCase):
    def test_local_heads_and_cache_layout(self):
        for tp, ratio in ((2, 2), (4, 2), (8, 4)):
            with self.subTest(tp=tp):
                k = 16 // tp
                v = ratio * k
                width = (2 * k + v) * 128
                cache = SimpleNamespace(
                    conv=[torch.empty(2, 3, width, 3, dtype=torch.bfloat16)],
                    temporal=torch.empty(2, 3, v, 128, 128, dtype=torch.bfloat16),
                )
                self.assertTrue(supports_gdn_state_pool(cache, tp, allow_gqa4=True))
                self.assertEqual(
                    supports_gdn_state_pool(cache, tp, allow_gqa4=False), ratio == 2
                )
                self.assertFalse(supports_gdn_state_pool(cache, 3, allow_gqa4=True))
                qkv = torch.arange(3 * width).view(3, width)
                views = HcuLinearGDNKernel._views(qkv, v, 128)
                for part, heads in zip(views, (k, k, v)):
                    self.assertEqual(part.shape, (3, heads, 128))
                    self.assertEqual(part.stride(0), width)
                torch.testing.assert_close(torch.cat(views, dim=1).flatten(1), qkv)
                cache.temporal = cache.temporal.transpose(-1, -2)
                self.assertFalse(supports_gdn_state_pool(cache, tp, allow_gqa4=True))
                cache.temporal = cache.temporal.contiguous().float()
                self.assertFalse(supports_gdn_state_pool(cache, tp, allow_gqa4=True))

    def test_extend_plan_preserves_slot_and_prefix_order(self):
        kernel = object.__new__(HcuLinearGDNKernel)
        offsets = Mock(return_value=([0, 1, 4], 4))
        kernel.lib = SimpleNamespace(prepare_varlen_chunk_offsets=offsets)
        batch = SimpleNamespace(
            extend_seq_lens_cpu=[1, 129], extend_prefix_lens=torch.tensor([7, 0])
        )
        meta = SimpleNamespace(
            query_start_loc=torch.tensor([0, 1, 130], dtype=torch.int32),
            mamba_cache_indices=torch.tensor([3, 1]),
        )
        plan = kernel.plan_extend(batch, meta)
        offsets.assert_called_once_with((0, 1, 130), 130)
        self.assertEqual(plan.cu.dtype, torch.int64)
        self.assertEqual(plan.offsets.tolist(), [0, 1, 4])
        self.assertEqual(plan.initial_u8.tolist(), [1, 0])
        meta.mamba_cache_indices = torch.tensor([3])
        with self.assertRaises(ValueError):
            kernel.plan_extend(batch, meta)

    def test_super_decode_owns_both_state_updates(self):
        kernel = object.__new__(HcuLinearGDNKernel)
        kernel.gdn = Mock()
        kernel.gdn.super_decode.return_value = torch.zeros(2, 8, 128)
        layer = Mock(head_k_dim=128, num_q_heads=4, num_v_heads=8)
        conv, pool, slots = object(), object(), torch.tensor([1, 0])
        out = kernel.super_decode(
            layer, Mock(), Mock(), conv, pool, slots, Mock(), 1e-6
        )
        self.assertEqual(out.shape, (2, 1024))
        kernel.gdn.super_decode.assert_called_once()
        args = kernel.gdn.super_decode.call_args.kwargs
        self.assertIs(args["conv_state"], conv)
        self.assertIs(args["ssm_states"], pool)
        self.assertIs(args["cache_indices"], slots)
        kernel.gdn.decode.assert_not_called()


class TestShardedTop1(unittest.TestCase):
    def setUp(self):
        self.info = SimpleNamespace(
            is_all_greedy=True,
            grammars=None,
            grammar_mask=None,
            logit_bias=None,
            has_custom_logit_processor=False,
            return_sampling_masks=None,
            acc_additive_penalties=None,
            acc_scaling_penalties=None,
            penalizer_orchestrator=None,
        )
        self.batch = SimpleNamespace(sampling_info=self.info, return_logprob=False)

    def test_exact_vocabulary_shards(self):
        for tp in (2, 4, 8):
            group = SimpleNamespace(world_size=tp, rank_in_group=tp - 1)
            size = 248320 // tp
            indices = SimpleNamespace(
                num_added_elements=0, org_vocab_start_index=(tp - 1) * size
            )
            head = SimpleNamespace(weight=torch.empty(size, 1), shard_indices=indices)
            self.assertTrue(supports_sharded_top1(head, 248320, group))
            head.weight = head.weight.half()
            self.assertFalse(supports_sharded_top1(head, 248320, group))
            head.weight = head.weight.bfloat16()
            indices.num_added_elements = 1
            self.assertFalse(supports_sharded_top1(head, 248320, group))
            indices.num_added_elements = 0
            indices.org_vocab_start_index -= 1
            self.assertFalse(supports_sharded_top1(head, 248320, group))

    def test_requests_requiring_logits(self):
        self.assertTrue(can_use_top1(self.batch, None))
        for name, value in (
            ("is_all_greedy", False),
            ("grammars", [object()]),
            ("grammar_mask", torch.ones(2)),
            ("logit_bias", torch.ones(2)),
            ("has_custom_logit_processor", True),
            ("return_sampling_masks", [False, True]),
            ("acc_additive_penalties", torch.ones(2)),
            ("acc_scaling_penalties", torch.ones(2)),
            ("penalizer_orchestrator", SimpleNamespace(is_required=True)),
        ):
            with self.subTest(name=name):
                old = getattr(self.info, name)
                setattr(self.info, name, value)
                self.assertFalse(can_use_top1(self.batch, None))
                setattr(self.info, name, old)
        self.assertFalse(
            can_use_top1(self.batch, SimpleNamespace(is_active=lambda _: True))
        )
        self.batch.return_logprob = True
        self.assertFalse(can_use_top1(self.batch, None))

    def test_replay_crops_padding_and_owns_ids(self):
        local = torch.arange(6, dtype=torch.bfloat16).view(3, 2)
        output = SimpleNamespace(shb_tp_shard=local, shb_tp_ids=torch.tensor([1, 0, 2]))
        gather = Mock(side_effect=lambda x, dim: torch.cat((x, x + 10), dim=dim))
        runner = SimpleNamespace(
            sampling_observer=None, tp_group=SimpleNamespace(all_gather=gather)
        )
        logits, ids = replay_top1(output, self.batch, runner, 2)
        self.assertIsNone(logits)
        gather.assert_not_called()
        output.shb_tp_ids.zero_()
        self.assertEqual(ids.tolist(), [1, 0])

        self.info.is_all_greedy = False
        logits, ids = replay_top1(output, self.batch, runner, 2)
        self.assertIsNone(ids)
        gather.assert_called_once()
        torch.testing.assert_close(
            logits, torch.tensor([[0.0, 1.0, 10.0, 11.0], [2.0, 3.0, 12.0, 13.0]])
        )


if __name__ == "__main__":
    unittest.main()
