"""Check DSPARK CP streaming order and KV write metadata without an HCU."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.aux_hidden_states import CPShardedAuxHiddenStates
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize("total_tokens", [23, 24])
def test_cp_aux_streaming_injects_every_real_row(total_tokens):
    from sglang.srt.layers.utils import hcu_cp_utils
    from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2

    cp_size = 4
    reference = torch.arange(48, dtype=torch.float32).view(24, 2)
    local = reference[::cp_size].contiguous()
    scratch_ptrs = set()
    ordered_ptrs = set()
    chunk_sizes = []
    writes = []

    def all_gather(out, rank_local):
        start = (rank_local.data_ptr() - local.data_ptr()) // (
            local.shape[1] * local.element_size()
        )
        count = len(rank_local)
        scratch_ptrs.add(out.data_ptr())
        out.copy_(
            reference[start * cp_size : (start + count) * cp_size]
            .view(count, cp_size, 2)
            .transpose(0, 1)
            .reshape_as(out)
        )

    def write(**kwargs):
        hidden = kwargs["target_hidden"]
        ordered_ptrs.add(hidden.data_ptr())
        chunk_sizes.append(len(hidden))
        writes.append({key: value.clone() for key, value in kwargs.items()})

    sharded = CPShardedAuxHiddenStates(
        local,
        cp_size,
        total_tokens,
        SimpleNamespace(world_size=cp_size, all_gather_into_tensor=all_gather),
    )
    cache_loc = torch.arange(total_tokens) * 3 + 60
    positions = torch.arange(total_tokens) % 12
    state_slot = torch.arange(total_tokens) // 12 + 9
    final_pos = state_slot + 20
    worker = SimpleNamespace(_kv_injector=SimpleNamespace(inject_target_hidden=write))
    iterator = hcu_cp_utils.iter_cp_aux_hidden_chunks
    with (
        patch.object(hcu_cp_utils, "use_symmetric_memory", return_value=nullcontext()),
        patch.object(hcu_cp_utils, "is_allocation_symmetric", return_value=False),
        patch.object(
            hcu_cp_utils,
            "iter_cp_aux_hidden_chunks",
            side_effect=lambda x: iterator(x, chunk_bytes=64),
        ),
    ):
        DSparkWorkerV2._inject_cp_aux_hidden(
            worker, sharded, cache_loc, positions, state_slot, final_pos
        )

    assert len(scratch_ptrs) == len(ordered_ptrs) == 1
    assert not scratch_ptrs.intersection(ordered_ptrs)
    assert chunk_sizes == [8, 8, total_tokens - 16]
    for key, expected in (
        ("target_hidden", reference[:total_tokens]),
        ("cache_loc", cache_loc),
        ("positions", positions),
        ("state_slot", state_slot),
        ("final_pos", final_pos),
    ):
        torch.testing.assert_close(
            torch.cat([entry[key] for entry in writes]), expected, rtol=0, atol=0
        )
