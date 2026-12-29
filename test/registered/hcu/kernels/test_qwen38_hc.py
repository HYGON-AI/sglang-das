"""Qwen3.8-Flash HIP mix stability. Run with PYTHONPATH=python.

Opt in with --json-model-override-args '{"text_config":{"qwen38_flash_ordered_hc":true}}'.
Use synthetic normalized inputs and weights. Compare against FP64 before
rounding and check identical rows across neighbor changes and graph replay.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.hc_mix_triton import fused_hc_mix, fused_hc_mix_supported
from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
from sglang.srt.models.qwen4_exp import _gated_residual_cls
from sglang.test.ci.ci_register import register_hcu_ci
from sglang.test.test_utils import CustomTestCase

register_hcu_ci(est_time=120, suite="stage-b-test-1-hcu-small")


def sample(*shape, scale=1.0):
    return (torch.randn(*shape) * scale).to(torch.bfloat16)


def reference(inputs, down, up):
    x = inputs.double()
    t = torch.nn.functional.silu((x @ down.double().T) / 4)
    return (torch.sigmoid(t @ up.double().T) * x).unflatten(-1, (4, 2560)).mean(-2)


def measure(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    start.record()
    for _ in range(100):
        fn()
    end.record()
    end.synchronize()
    return (
        round(start.elapsed_time(end) * 10, 2),
        torch.cuda.max_memory_allocated() - base,
    )


def check(enabled, inputs, down, up, ref):
    cfg = SimpleNamespace(
        model_type="qwen4_exp_text", hc_count=4, hc_lowrank=320, hidden_size=2560
    )
    assert _gated_residual_cls(cfg) is GatedResidual
    cfg.qwen38_flash_ordered_hc = enabled
    cls = _gated_residual_cls(cfg)
    cfg.hidden_size = 2048
    assert _gated_residual_cls(cfg) is GatedResidual
    assert (cls._fused_mix is fused_hc_mix) == (not enabled)
    layer = cls(
        HyperConnectionConfig(
            hidden_size=2560, hc_lowrank=320, hc_per_branch_norm=True
        ),
        use_combine=False,
    )
    layer.hc_norm = torch.nn.Identity()
    layer.input_mix_weight_down.weight.copy_(down)
    layer.input_mix_weight_up.weight.copy_(up)
    assert not layer._jit_mix_ok
    assert not fused_hc_mix_supported(inputs[0].repeat(2, 1), down, up)
    changed = [0, 0]
    neighbor = [0, 0]
    worst = 0.0
    for n in (1, 2, 3, 4, 8, 12, 16):
        x = inputs[0, :n].clone()
        assert fused_hc_mix_supported(x, down, up)

        def run():
            return layer.mix(x)[0]

        for _ in range(5):
            run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = run()
        print(
            enabled,
            n,
            "eager us/bytes",
            measure(run),
            "replay us/bytes",
            measure(graph.replay),
        )
        seen = {}
        for mode in range(2):
            for _ in range(16):
                for case in range(3):
                    x.copy_(inputs[case, :n])
                    if mode:
                        graph.replay()
                        out = y.cpu()
                    else:
                        out = run().cpu()
                    changed[mode] += int(
                        not torch.equal(
                            out.view(torch.int16),
                            seen.setdefault(case, out).view(torch.int16),
                        )
                    )
                    if case == 1 and n > 1:
                        neighbor[mode] += int(
                            not torch.equal(
                                out[0].view(torch.int16), seen[0][0].view(torch.int16)
                            )
                        )
                    expected = ref[case, :n]
                    error = (
                        ((out.double() - expected).norm(dim=-1) / expected.norm(dim=-1))
                        .max()
                        .item()
                    )
                    assert error < 0.01, error
                    worst = max(worst, error)
        del graph, y
    print(
        "ordered",
        enabled,
        "changed /336",
        changed,
        "neighbor /96",
        neighbor,
        "max relative L2",
        worst,
    )
    if enabled:
        assert not any(changed + neighbor)


class TestQwen38Hc(CustomTestCase):
    def test_ordered_hc(self):
        assert torch.version.hip
        torch.manual_seed(38)
        inputs = sample(3, 16, 10240)
        inputs[1, 0].copy_(inputs[0, 0])
        down = sample(320, 10240, scale=0.04)
        up = sample(10240, 320, scale=0.05)
        ref = reference(inputs, down, up)
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
            x, d, u = inputs.cuda(), down.cuda(), up.cuda()
            for enabled in (False, True):
                check(enabled, x, d, u, ref)


if __name__ == "__main__":
    unittest.main()
