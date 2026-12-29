"""HIP layer regression. Run with PYTHONPATH=python on one HCU.

For Qwen3.8-Flash only, opt in via
--json-model-override-args '{"text_config":{"qwen38_flash_empty_verify":true}}'.
Exercise the actual fused QK preparation, with synthetic projections and
stand-ins for attention, HC and distributed operations. No scheduler required.

See test_qwen38_empty.md for deployment and reproduction.
"""

import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.srt.models import qwen4_exp as model
from sglang.test.ci.ci_register import register_hcu_ci
from sglang.test.test_utils import CustomTestCase

register_hcu_ci(est_time=120, suite="stage-b-test-1-hcu-small")


Mode = model.ForwardMode


class LocalLayer(model.Qwen4ExpAttentionDecoderLayer):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.config = NS(model_type="qwen4_exp_text", num_experts=1)
        self.attn_tp_size = 1
        self.attn_output_gate = True
        self.num_heads, self.head_dim = 2, 128
        self.q_size, self.kv_size = 256, 128
        self.q_norm = self.k_norm = NS(
            weight=torch.ones(128, device="cuda", dtype=torch.bfloat16),
            variance_epsilon=1e-6,
        )
        self.qkv_proj = lambda x: (x, None)
        self.rotary_emb = lambda pos, q, k: (q, k)
        self.attn_hyper_connection = self.mlp_hyper_connection = NS(
            mix=lambda x: (x, None), combine=lambda x, r: x
        )
        self.mlp = self.ffn
        self.events = []

    def _prepare_qwen4_exp_attn(self, x, *args, **kwargs):
        return x, None

    def self_attention(self, positions, hidden_states, forward_batch):
        self.events.append("attention")
        q, k, v, g = self._prepare_qkv_gate(positions, hidden_states, forward_batch)
        return torch.cat((q, k, v, g), dim=-1)

    def _qwen4_exp_use_dp_moe_gather(self):
        return True

    def _qwen4_exp_use_attn_tp_a2a_scatter(self):
        return False

    def ffn(self, x, batch):
        self.events.append("ffn")
        return x + 1


def main():
    assert torch.version.hip
    distributed = int(os.environ.get("WORLD_SIZE", "1")) == 8
    if distributed:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
        assert dist.get_world_size() == 8
        rank = dist.get_rank()
    layer = LocalLayer()
    events = layer.events
    parallel = NS(attn_cp_size=1, attn_dcp_size=1)
    context = NS(input_scattered=False)

    def transfer(name):
        def copy(out, x, batch):
            events.append(name)
            out[: len(x)].copy_(x)

        return copy

    def step(x, mode):
        events.clear()
        out, _ = layer(None, x, None, NS(forward_mode=mode))
        assert events == (["attention"] if len(x) else []) + (
            [] if mode.is_idle() else ["reduce"]
        ) + ["gather", "ffn", "scatter"], events
        return out.clone()

    def reduce(x):
        events.append("reduce")
        return x

    torch.manual_seed(38)
    data = torch.randn(32, 768, device="cuda", dtype=torch.bfloat16)
    buf = torch.zeros_like(data)
    with patch.multiple(
        model,
        get_parallel=lambda: parallel,
        get_attn_tp_context=lambda: context,
        attn_tp_all_reduce=reduce,
        get_tp_group=lambda: None,
        get_global_dp_buffer=lambda group: buf,
        get_local_dp_buffer=lambda group: torch.empty_like(current),
        dp_gather_replicate=transfer("gather"),
        dp_scatter=lambda out, x, batch: transfer("scatter")(out, x[: len(out)], batch),
        should_use_dp_reduce_scatterv=lambda: False,
    ):
        current = data[:0]
        assert step(current, Mode.IDLE).shape == (0, 768)
        ref = {}
        for n in (1, 4, 32):
            current = data[:n]
            ref[n] = step(current, Mode.TARGET_VERIFY)
        for enabled, tp, cp, sp in [
            (False, 1, 1, False),
            (True, 2, 1, False),
            (True, 1, 2, False),
            (True, 1, 1, True),
        ]:
            layer.config.qwen38_flash_empty_verify = enabled
            layer.attn_tp_size = tp
            parallel.attn_cp_size = cp
            context.input_scattered = sp
            current = data[:0]
            try:
                step(current, Mode.TARGET_VERIFY)
            except RuntimeError as e:
                assert "ambiguous" in str(e) and events == ["attention"], str(e)
            else:
                raise AssertionError("unexpected bypass")
        print("original fused gate error reproduced, negative controls passed")
        context.input_scattered = False
        for n, mode in [
            (0, Mode.IDLE),
            (0, Mode.TARGET_VERIFY),
            (1, Mode.DECODE),
            (4, Mode.TARGET_VERIFY),
            (32, Mode.EXTEND),
            (0, Mode.TARGET_VERIFY),
            (4, Mode.TARGET_VERIFY),
        ]:
            current = data[:n]
            out = step(current, mode)
            assert out.shape == current.shape
            if n:
                assert torch.equal(out, ref[n])
            print(mode.name, n, events)

        if distributed:
            # torchrun --standalone --nproc-per-node=8 <this file>
            # Use disjoint slots so even empty peers join the same collective.
            slots = torch.empty(8, 32, 768, device="cuda", dtype=data.dtype)

            def gather(out, x, batch):
                events.append("gather")
                slots.zero_()
                slots[rank, : len(x)].copy_(x)
                dist.all_reduce(slots)

            def scatter(out, x, batch):
                events.append("scatter")
                out.copy_(x.view_as(slots)[rank, : len(out)])

            with patch.multiple(
                model,
                dp_gather_replicate=gather,
                dp_scatter=scatter,
                get_global_dp_buffer=lambda group: slots.flatten(0, 1),
            ):
                for last, mode in [
                    (0, Mode.IDLE),
                    (0, Mode.TARGET_VERIFY),
                    (4, Mode.TARGET_VERIFY),
                ]:
                    n, local = (
                        (1, Mode.DECODE)
                        if rank < 6
                        else ((32, Mode.EXTEND) if rank == 6 else (last, mode))
                    )
                    current = data[:n]
                    out = step(current, local)
                    assert out.shape == current.shape
                    if n:
                        assert torch.equal(out, ref[n])
                    assert torch.count_nonzero(slots[7, last:]) == 0
                    assert torch.equal(slots[6] + 1, ref[32])
                print("mixed steps passed", rank)
            dist.destroy_process_group()


class TestQwen38Empty(CustomTestCase):
    def test_empty_verify(self):
        main()


if __name__ == "__main__":
    unittest.main()
