# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.quantization import fp8 as diffusion_fp8
from sglang.srt.layers.quantization import fp8_utils


@pytest.fixture
def hcu_gemm(monkeypatch):
    monkeypatch.setattr(fp8_utils, "_is_hcu", True)
    monkeypatch.setattr(fp8_utils, "_is_hip", True)
    monkeypatch.setattr(fp8_utils, "_is_cuda", False)

    def gemm(a, b, sx, sw, m, n, k, layout, dtype, bias):
        assert a.shape == (m, k) and a.is_contiguous()
        assert b.shape == (n, k) and b.is_contiguous()
        assert sx.shape == (m, 1) and sx.is_contiguous()
        assert sw.shape == (n, 1) and sw.is_contiguous()
        assert layout == "NT" and bias is None
        return True, torch.full((1, m, n), 1.5, dtype=dtype)

    backend = Mock(side_effect=gemm)
    monkeypatch.setattr(
        fp8_utils, "hipblaslt_w8a8_channelwise_gemm", backend, raising=False
    )
    return backend


@pytest.mark.parametrize("input_kind", ["static", "dynamic", "prequantized", "tuple"])
@pytest.mark.parametrize("channel_scales", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_shared_hcu_gemm_preserves_quantization_layout_scales_and_bias(
    monkeypatch, hcu_gemm, input_kind, channel_scales, dtype
):
    x = torch.ones(2, 3, 16, dtype=dtype)
    qinput = x.reshape(6, 16).to(torch.float8_e4m3fn)
    weight = torch.ones(32, 16, dtype=torch.float8_e4m3fn).t()
    weight_scale = (
        torch.linspace(0.125, 0.25, 32) if channel_scales else torch.tensor(0.125)
    )
    input_scale = torch.tensor(0.25)
    x_scale = input_scale
    if input_kind in ("dynamic", "tuple"):
        x_scale = torch.linspace(0.25, 0.5, 6).reshape(6, 1)
    static_quant = Mock(return_value=(qinput, x_scale))
    dynamic_quant = Mock(return_value=(qinput, x_scale))
    monkeypatch.setattr(fp8_utils, "static_quant_fp8", static_quant)
    monkeypatch.setattr(fp8_utils, "scaled_fp8_quant", dynamic_quant)
    monkeypatch.setattr(fp8_utils, "per_token_group_quant_fp8", dynamic_quant)
    kwargs = dict(input_scale=input_scale)
    if input_kind == "dynamic":
        kwargs["input_scale"] = None
    elif input_kind == "prequantized":
        x = qinput.reshape(2, 3, 16)
        kwargs["pre_quant_output_dtype"] = dtype
    elif input_kind == "tuple":
        x = (qinput.reshape(2, 3, 16), x_scale.reshape(2, 3, 1))
        kwargs = {}
    output_dtype = torch.bfloat16 if input_kind == "tuple" else dtype
    bias = torch.full((32,), 0.125, dtype=output_dtype)
    output = fp8_utils.apply_fp8_linear(
        x, weight, weight_scale, bias=bias, cutlass_fp8_supported=False, **kwargs
    )

    assert output.shape == (2, 3, 32)
    assert output.dtype == output_dtype
    assert torch.equal(output, torch.full_like(output, 1.625))
    hcu_gemm.assert_called_once()
    a, b, sx, sw, *_ = hcu_gemm.call_args.args
    assert a.data_ptr() == qinput.data_ptr()
    assert b.data_ptr() == weight.data_ptr()
    assert torch.equal(sx, x_scale.reshape(-1, 1).expand(6, 1))
    assert torch.equal(sw, weight_scale.reshape(-1, 1).expand(32, 1))
    assert static_quant.call_count == (input_kind == "static")
    assert dynamic_quant.call_count == (input_kind == "dynamic")
    if input_kind == "static":
        assert static_quant.call_args.args[1] is input_scale


def test_hcu_compressed_quantization_crops_padding_before_bias(monkeypatch, hcu_gemm):
    x = torch.ones(2, 16, dtype=torch.bfloat16)
    qinput = torch.ones(17, 16, dtype=torch.float8_e4m3fn)
    quant = Mock(return_value=(qinput, torch.full((17, 1), 0.25)))
    monkeypatch.setattr(fp8_utils, "scaled_fp8_quant", quant)
    output = fp8_utils.apply_fp8_linear(
        x,
        torch.ones(32, 16, dtype=torch.float8_e4m3fn).t(),
        torch.tensor(0.125),
        bias=torch.full((32,), 0.125, dtype=x.dtype),
        cutlass_fp8_supported=False,
        compressed_tensor_quant=True,
    )
    assert quant.call_args.kwargs["num_token_padding"] == 17
    assert hcu_gemm.call_args.args[4:7] == (17, 32, 16)
    assert output.shape == (2, 32)
    assert torch.equal(output, torch.full_like(output, 1.625))


def test_non_hcu_keeps_scaled_mm(monkeypatch, hcu_gemm):
    monkeypatch.setattr(fp8_utils, "_is_hcu", False)
    x = torch.ones(2, 16, dtype=torch.bfloat16)
    monkeypatch.setattr(
        fp8_utils,
        "static_quant_fp8",
        Mock(return_value=(x.to(torch.float8_e4m3fn), torch.tensor(0.25))),
    )
    scaled_mm = Mock(return_value=torch.ones(2, 32, dtype=x.dtype))
    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)
    output = fp8_utils.apply_fp8_linear(
        x,
        torch.ones(32, 16, dtype=torch.float8_e4m3fn).t(),
        torch.tensor(0.125),
        input_scale=torch.tensor(0.25),
        cutlass_fp8_supported=False,
    )
    assert output.shape == (2, 32)
    hcu_gemm.assert_not_called()
    scaled_mm.assert_called_once()


def test_diffusion_uses_shared_entry_without_pipeline_dispatch(monkeypatch):
    monkeypatch.setattr(diffusion_fp8, "_is_cuda", False)
    monkeypatch.setattr(diffusion_fp8, "cutlass_fp8_supported", lambda: False)
    monkeypatch.setattr(diffusion_fp8, "dispatch_w8a8_block_fp8_linear", lambda: None)
    method = diffusion_fp8.Fp8LinearMethod(
        diffusion_fp8.Fp8Config(
            is_checkpoint_fp8_serialized=True, activation_scheme="static"
        )
    )
    shared = Mock(return_value=torch.ones(2, 32, dtype=torch.bfloat16))
    monkeypatch.setattr(diffusion_fp8, "apply_fp8_linear", shared)
    layer = SimpleNamespace(
        weight=torch.ones(32, 16, dtype=torch.float8_e4m3fn).t(),
        weight_scale=torch.tensor(0.125),
        input_scale=torch.tensor(0.25),
    )
    x = torch.ones(2, 16, dtype=torch.bfloat16)
    assert method.apply(layer, x) is shared.return_value
    shared.assert_called_once()
    assert shared.call_args.kwargs["input"] is x
    assert shared.call_args.kwargs["weight_scale"] is layer.weight_scale
