# SPDX-License-Identifier: Apache-2.0
"""Eligibility and replay rules for the gfx946 TP decode graph."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def supports_sharded_top1(lm_head, vocab_size: int, group) -> bool:
    """Each rank must own exactly one contiguous, unpadded vocabulary range."""
    shard = getattr(lm_head, "shard_indices", None)
    weight = getattr(lm_head, "weight", None)
    return (
        vocab_size == 248320
        and group.world_size in (2, 4, 8)
        and shard is not None
        and weight is not None
        and weight.ndim == 2
        and weight.dtype in (torch.bfloat16, torch.float32)
        and shard.num_added_elements == 0
        and weight.shape[0] * group.world_size == vocab_size
        and shard.org_vocab_start_index == group.rank_in_group * weight.shape[0]
    )


def can_use_top1(batch: ForwardBatch, observer) -> bool:
    """Check the real replay batch before bypassing the dense sampler."""
    info = batch.sampling_info
    if info is None or not info.is_all_greedy or batch.return_logprob:
        return False
    return not (
        info.grammars
        or info.grammar_mask is not None
        or info.logit_bias is not None
        or info.has_custom_logit_processor
        or any(info.return_sampling_masks or [])
        or info.acc_additive_penalties is not None
        or info.acc_scaling_penalties is not None
        or (
            info.penalizer_orchestrator is not None
            and info.penalizer_orchestrator.is_required
        )
        or (observer is not None and observer.is_active(info))
    )


def replay_top1(output, batch: ForwardBatch, runner, num_tokens: int):
    """Return either float logits or token IDs outside the captured graph."""
    if can_use_top1(batch, runner.sampling_observer):
        # A subsequent graph replay can overwrite the shared ID buffer.
        return None, output.shb_tp_ids[:num_tokens].clone()
    local = output.shb_tp_shard[:num_tokens]
    return runner.tp_group.all_gather(local, dim=-1).float(), None
