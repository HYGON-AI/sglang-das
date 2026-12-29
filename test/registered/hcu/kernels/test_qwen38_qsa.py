"""Qwen3.8-Flash HIP Top-512. Run with PYTHONPATH=python.

Opt in with --json-model-override-args '{"text_config":{"qwen38_flash_exact_topk":true}}'.
"""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.kernels.ops.elementwise.fast_topk import fast_topk
from sglang.srt.layers.attention.qsa import qsa_indexer as qsa
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_hcu_ci
from sglang.test.test_utils import CustomTestCase

register_hcu_ci(est_time=120, suite="stage-b-test-1-hcu-small")


def time_us(fn):
    for _ in range(5):
        fn()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(100):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 10


def boundaries():
    for n in (4095, 4096, 4097, 8192, 16384):
        x = torch.ones((20, n), device="cuda")
        lens = torch.full((20,), n, dtype=torch.int32, device="cuda")
        start = torch.zeros_like(lens)

        def old():
            return fast_topk(x, lens, 512, start)

        def new():
            return qsa._qwen38_topk(x, start, lens)

        x[:, -511:] += 2**-14

        def misses(i):
            return ((i >= n - 511).sum(1) != 511).sum().item()

        before, after = misses(old()), misses(new())
        print(n, before, after, time_us(old), time_us(new))
        assert after == 0
        x.normal_()
        print("normal", n, time_us(old), time_us(new))
        assert torch.equal(
            x.gather(1, new().long()).sort().values, x.sort().values[:, -512:]
        )
        other = fast_topk(x, lens, 2048, start)
        assert torch.equal(
            x.gather(1, other.long()).sort().values, x.sort().values[:, -2048:]
        )


class Selector(qsa.QSAIndexer):
    def __init__(self, config):
        torch.nn.Module.__init__(self)
        self.layer_id = 0
        self.token_topk, self.compress_ratio, self.block_topk = 2048, 4, 512
        self.index_n_heads = 4
        self._exact_topk = qsa._use_qwen38_topk(config, 512)

    def project_qk(self, x, *args, **kwargs):
        return x, None, False

    def update_key_state_and_compress(self, *args, **kwargs):
        pass


def exercise(mode, replays):
    sizes = [
        0,
        1,
        511,
        512,
        513,
        4095,
        4096,
        4097,
        8192,
        16384,
        8192,
        8192,
        8192,
        8192,
        8192,
        8192,
    ]
    n = len(sizes)
    lengths = torch.tensor(sizes, device="cuda", dtype=torch.int32)
    offset = 7 if mode == ForwardMode.EXTEND else 0
    starts = torch.full_like(lengths, offset)
    pos = 4 * lengths + 1
    ids = torch.arange(n, device="cuda")
    x = torch.empty(n, 16396, device="cuda")
    meta = NS(
        decode_logical_positions=pos,
        get_token_to_batch_idx=lambda: ids,
        pending_ring_slots=ids,
        token_to_kv_pool=None,
        get_decode_mqa_inputs=lambda layer: (x, None, lengths, x.size(1)),
        get_seqlens_int32=lambda: pos + 1,
        get_prefill_mqa_inputs=lambda *args: (x, starts, starts + lengths, pos + 1),
    )
    config = NS(model_type="qwen4_exp_text")
    default = Selector(config)
    config.qwen38_flash_exact_topk = False
    assert not Selector(config)._exact_topk
    assert not default._exact_topk
    config.qwen38_flash_exact_topk = True
    target = Selector(config)
    config.model_type = "other"
    assert not Selector(config)._exact_topk
    assert target._exact_topk and not qsa._use_qwen38_topk(config, 2048)

    def run(layer):
        return layer.forward_cuda(x, pos, NS(forward_mode=mode), meta)

    def fill(reverse):
        x.fill_(float("inf"))
        for i, size in enumerate(sizes):
            row = x[i, offset : offset + size]
            row.fill_(1.0)
            row[-511:] += 2**-14
            if i == 10:
                row.fill_(0)
            if i == 11:
                row[::3] = -float("inf")
            if i == 12:
                row.copy_(torch.arange(size, device="cuda") * 2**-23 - 1)
            if i == 13:
                row[:16] = 3
            if i == 14:
                row.normal_()
            if i == 15:
                row[::2] = -0.0
            if reverse:
                row.copy_(row.flip(0))

    def errors(out):
        bad = 0
        for i, size in enumerate(sizes):
            count = min(512, size)
            tok = out[i, : 4 * count].view(-1, 4)
            index = tok[:, 0].long() // 4
            assert (
                index.unique().numel() == count
                and ((index >= 0) & (index < size)).all()
            )
            assert torch.equal(tok, index[:, None] * 4 + torch.arange(4, device="cuda"))
            assert out[i, 4 * count : 4 * count + 2].tolist() == [
                4 * size,
                4 * size + 1,
            ]
            assert (out[i, 4 * count + 2 :] == -1).all()
            values = x[i, offset : offset + size]
            ref = values.sort(descending=True).values[:count]
            bad += int(not torch.equal(values[index].sort(descending=True).values, ref))
        return bad

    with patch.multiple(
        qsa, qsa_mqa_prefill=lambda *args: x, qsa_mqa_decode=lambda *args, **kw: x
    ):
        fill(False)
        before = errors(run(default))
        assert errors(run(target)) == 0
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = run(target)
        for rep in range(replays):
            fill(rep % 2 == 0)
            graph.replay()
            assert errors(out) == 0
        print(mode.name, before, "-> 0", n * (1 + replays))


class TestQwen38Qsa(CustomTestCase):
    def test_exact_topk(self):
        torch.manual_seed(38)
        with torch.cuda.stream(torch.cuda.Stream()):
            boundaries()
            for mode, replays in [
                (ForwardMode.EXTEND, 328),
                (ForwardMode.DECODE, 328),
                (ForwardMode.TARGET_VERIFY, 327),
            ]:
                exercise(mode, replays)


if __name__ == "__main__":
    unittest.main()
