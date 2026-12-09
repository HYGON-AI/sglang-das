# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from lightop import gemm_ops

from sglang.multimodal_gen.configs.pipeline_configs.flux import (
    Flux2KleinBasePipelineConfig,
    Flux2KleinPipelineConfig,
    Flux2PipelineConfig,
)
from sglang.multimodal_gen.runtime import server_args as server_args_module
from sglang.multimodal_gen.runtime.layers.quantization import fp8


@pytest.fixture
def setup_linear(monkeypatch):
    monkeypatch.setattr(fp8, "_is_cuda", False)
    monkeypatch.setattr(fp8, "cutlass_fp8_supported", lambda: False)
    monkeypatch.setattr(fp8, "dispatch_w8a8_block_fp8_linear", lambda: None)
    method = fp8.Fp8LinearMethod(
        fp8.Fp8Config(is_checkpoint_fp8_serialized=True, activation_scheme="static")
    )
    monkeypatch.setattr(fp8, "_is_hip", True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(gcnArchName="gfx92a:sramecc+:xnack-"),
    )
    config = Flux2KleinPipelineConfig()
    config.dit_config.arch_config.hidden_size = 4096
    args = SimpleNamespace(
        pipeline_config=config,
        num_gpus=1,
        enable_torch_compile=False,
        enable_breakable_cuda_graph=False,
    )
    monkeypatch.setattr(server_args_module._server_args, "_global_server_args", args)
    x = torch.ones(1, 2, 4, dtype=torch.bfloat16)
    layer = SimpleNamespace(
        weight=torch.ones(3, 4, dtype=torch.float8_e4m3fn).t(),
        weight_scale=torch.tensor(0.125),
        input_scale=torch.tensor(0.25),
    )
    quant = Mock(
        return_value=(torch.ones(2, 4, dtype=torch.float8_e4m3fn), layer.input_scale)
    )
    lightop = Mock(return_value=(True, torch.ones(1, 2, 3, dtype=x.dtype)))
    original = Mock(return_value=torch.full((1, 2, 3), 7, dtype=x.dtype))
    monkeypatch.setattr(fp8, "static_quant_fp8", quant)
    monkeypatch.setattr(gemm_ops, "hipblaslt_w8a8_channelwise_gemm", lightop)
    monkeypatch.setattr(fp8, "apply_fp8_linear", original)
    return method, layer, x, args, quant, lightop, original


@pytest.mark.parametrize("num_gpus", [1, 2, 4, 8])
def test_flux2_static_quant_and_separate_bias_are_preserved(setup_linear, num_gpus):
    method, layer, x, args, quant, lightop, original = setup_linear
    args.num_gpus = num_gpus
    bias = torch.full((3,), 0.5, dtype=x.dtype)
    output = method.apply(layer, x, bias)

    original.assert_not_called()
    assert quant.call_args.args[1] is layer.input_scale
    qinput, weight, sx, sw, m, n, k, layout, dtype, fused_bias = lightop.call_args.args
    assert qinput is quant.return_value[0]
    assert weight.shape == (3, 4) and weight.is_contiguous()
    assert weight.data_ptr() == layer.weight.data_ptr()
    assert sx.shape == (2, 1) and sx.is_contiguous()
    assert sw.shape == (3, 1) and sw.is_contiguous()
    assert torch.equal(sx, torch.full_like(sx, 0.25))
    assert torch.equal(sw, torch.full_like(sw, 0.125))
    assert (m, n, k, layout, dtype, fused_bias) == (
        2,
        3,
        4,
        "NT",
        torch.bfloat16,
        None,
    )
    assert output.shape == (1, 2, 3)
    assert torch.equal(output, torch.full_like(output, 1.5))


@pytest.mark.parametrize(
    "case",
    [
        "other_model",
        "flux2",
        "klein_base",
        "klein_4b",
        "other_gpu",
        "compile",
        "cuda_graph",
        "dynamic_quant",
        "vector_scales",
        "other_dtype",
        "non_hip",
        "cpu",
        "no_server_args",
    ],
)
def test_other_models_and_configurations_keep_original_path(
    setup_linear, monkeypatch, case
):
    method, layer, x, args, quant, lightop, original = setup_linear
    if case == "other_model":
        args.pipeline_config = SimpleNamespace()
    elif case == "flux2":
        args.pipeline_config = Flux2PipelineConfig()
    elif case == "klein_base":
        args.pipeline_config = Flux2KleinBasePipelineConfig()
    elif case == "klein_4b":
        args.pipeline_config.dit_config.arch_config.hidden_size = 3072
    elif case == "other_gpu":
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda device: SimpleNamespace(gcnArchName="gfx938"),
        )
    elif case == "compile":
        args.enable_torch_compile = True
    elif case == "cuda_graph":
        args.enable_breakable_cuda_graph = True
    elif case == "dynamic_quant":
        layer.input_scale = None
    elif case == "vector_scales":
        layer.weight_scale = torch.ones(3)
    elif case == "other_dtype":
        x = x.to(torch.float16)
    elif case == "non_hip":
        monkeypatch.setattr(fp8, "_is_hip", False)
    elif case == "cpu":
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: False))
    elif case == "no_server_args":
        monkeypatch.setattr(
            server_args_module._server_args, "_global_server_args", None
        )

    result = method.apply(layer, x)

    assert result is original.return_value
    original.assert_called_once()
    assert original.call_args.kwargs["input_scale"] is layer.input_scale
    quant.assert_not_called()
    lightop.assert_not_called()
