# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from safetensors.torch import save_file

from sglang.multimodal_gen.configs.models.dits.flux import FluxArchConfig
from sglang.multimodal_gen.runtime.loader.flux2_weights import (
    flux2_fp8_weights_iterator,
    inspect_flux2_fp8_checkpoint,
)


def write_checkpoint(tmp_path, *, dynamic=False):
    tensors = {
        "double_blocks.0.img_attn.qkv.weight": torch.arange(24)
        .reshape(6, 4)
        .to(torch.float8_e4m3fn),
        "double_blocks.0.txt_attn.qkv.weight": torch.arange(24)
        .reshape(6, 4)
        .to(torch.float8_e4m3fn),
        "double_blocks.0.img_mlp.0.weight": torch.ones(
            12, 4, dtype=torch.float8_e4m3fn
        ),
        "single_blocks.0.linear1.weight": torch.ones(18, 4, dtype=torch.float8_e4m3fn),
        "double_blocks.0.img_attn.norm.query_norm.scale": torch.ones(
            2, dtype=torch.bfloat16
        ),
        "final_layer.adaLN_modulation.1.weight": torch.arange(16)
        .reshape(4, 4)
        .to(torch.bfloat16),
        "img_in.weight": torch.ones(2, 4, dtype=torch.bfloat16),
    }
    layers = {}
    for name in list(tensors):
        if tensors[name].dtype != torch.float8_e4m3fn:
            continue
        prefix = name.removesuffix(".weight")
        layers[prefix] = {"format": "float8_e4m3fn"}
        tensors[prefix + ".weight_scale"] = torch.tensor(0.125)
        if not dynamic:
            tensors[prefix + ".input_scale"] = torch.tensor(0.25)
    path = tmp_path / "model.safetensors"
    metadata = {
        "_quantization_metadata": json.dumps(
            {"format_version": "1.0", "layers": layers}
        )
    }
    save_file(tensors, path, metadata=metadata)
    return str(path), tensors, metadata


@pytest.mark.parametrize("dynamic", [False, True])
def test_config_preserves_activation_scales_and_bf16_layers(tmp_path, dynamic):
    path, _, _ = write_checkpoint(tmp_path, dynamic=dynamic)
    config = inspect_flux2_fp8_checkpoint([path], FluxArchConfig().param_names_mapping)
    assert config.is_checkpoint_fp8_serialized
    assert config.activation_scheme == ("dynamic" if dynamic else "static")
    assert set(config.ignored_layers) == {"norm_out.linear", "x_embedder"}


def test_iterator_splits_qkv_preserves_scales_and_swaps_output_modulation(tmp_path):
    path, source, _ = write_checkpoint(tmp_path)
    converted = dict(
        flux2_fp8_weights_iterator([path], FluxArchConfig().param_names_mapping)
    )
    for modality, projections in (
        ("img", ("to_q", "to_k", "to_v")),
        ("txt", ("add_q_proj", "add_k_proj", "add_v_proj")),
    ):
        original = source[f"double_blocks.0.{modality}_attn.qkv.weight"]
        for projection, expected in zip(projections, original.chunk(3)):
            prefix = f"transformer_blocks.0.attn.{projection}"
            assert torch.equal(
                converted[prefix + ".weight"].view(torch.uint8),
                expected.view(torch.uint8),
            )
            torch.testing.assert_close(
                converted[prefix + ".weight_scale"], torch.tensor([0.125])
            )
            torch.testing.assert_close(
                converted[prefix + ".input_scale"], torch.tensor([0.25])
            )
    torch.testing.assert_close(
        converted["transformer_blocks.0.ff.linear_in.weight_scale"],
        torch.full((2,), 0.125),
    )
    torch.testing.assert_close(
        converted["single_transformer_blocks.0.attn.to_qkv_mlp_proj.input_scale"],
        torch.full((5,), 0.25),
    )
    output_modulation = source["final_layer.adaLN_modulation.1.weight"]
    torch.testing.assert_close(
        converted["norm_out.linear.weight"],
        torch.cat((output_modulation[2:], output_modulation[:2])),
    )
    assert "transformer_blocks.0.attn.norm_q.weight" in converted


def test_unquantized_and_preconverted_checkpoints_use_existing_loading(tmp_path):
    path = tmp_path / "model.safetensors"
    save_file({"transformer_blocks.0.attn.to_q.weight": torch.ones(2, 4)}, path)
    assert inspect_flux2_fp8_checkpoint([str(path)], {}) is None
    save_file(
        {
            "transformer_blocks.0.attn.to_q.weight": torch.ones(
                2, 4, dtype=torch.float8_e4m3fn
            )
        },
        path,
        metadata={"quantization_config": json.dumps({"quant_method": "fp8"})},
    )
    assert inspect_flux2_fp8_checkpoint([str(path)], {}) is None


def test_missing_scale_fails_before_model_construction(tmp_path):
    path, tensors, metadata = write_checkpoint(tmp_path)
    del tensors["double_blocks.0.img_attn.qkv.weight_scale"]
    save_file(tensors, path, metadata=metadata)
    with pytest.raises(ValueError, match="missing checkpoint tensors"):
        inspect_flux2_fp8_checkpoint([path], FluxArchConfig().param_names_mapping)


def test_mixed_activation_schemes_are_rejected(tmp_path):
    path, tensors, metadata = write_checkpoint(tmp_path)
    del tensors["double_blocks.0.img_attn.qkv.input_scale"]
    save_file(tensors, path, metadata=metadata)
    with pytest.raises(ValueError, match="same activation scheme"):
        inspect_flux2_fp8_checkpoint([path], FluxArchConfig().param_names_mapping)
