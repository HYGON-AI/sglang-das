# SPDX-License-Identifier: Apache-2.0

import json
import re
from collections.abc import Generator

import torch
from safetensors import safe_open

from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8Config
from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping
from sglang.multimodal_gen.runtime.loader.weight_utils import (
    safetensors_weights_iterator,
)
from sglang.multimodal_gen.runtime.utils.quantization_utils import (
    inspect_comfy_quant_markers,
)


def inspect_flux2_fp8_checkpoint(
    paths: list[str], param_names_mapping: dict
) -> Fp8Config | None:
    packed_fp8 = False
    for path in paths:
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            serialized = (checkpoint.metadata() or {}).get("_quantization_metadata")
            if serialized is None:
                continue
            layers = json.loads(serialized).get("layers", {})
            packed_fp8 |= any(
                prefix.startswith("double_blocks.")
                and ".qkv" in prefix
                and marker.get("format") == "float8_e4m3fn"
                for prefix, marker in layers.items()
            )
    if not packed_fp8:
        return None

    markers = inspect_comfy_quant_markers(paths)
    if any(marker["format"] != "float8_e4m3fn" for marker in markers.values()):
        raise ValueError("FLUX.2 packed FP8 weights require float8_e4m3fn layers")
    activation_schemes = {marker["_activation_scheme"] for marker in markers.values()}
    if len(activation_schemes) != 1:
        raise ValueError("FLUX.2 FP8 layers must use the same activation scheme")

    mapper = get_param_names_mapping(param_names_mapping)
    ignored_layers = []
    for path in paths:
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            for name in checkpoint.keys():
                tensor = checkpoint.get_slice(name)
                if name.endswith(".weight") and len(tensor.get_shape()) == 2:
                    if name.removesuffix(".weight") in markers:
                        if tensor.get_dtype() != "F8_E4M3":
                            raise ValueError(f"Expected FP8 weight for {name}")
                    elif tensor.get_dtype() in ("BF16", "F16", "F32"):
                        ignored_layers.append(mapper(name)[0].removesuffix(".weight"))
                if name.endswith((".input_scale", ".weight_scale")):
                    if tensor.get_shape() not in ([], [1]):
                        raise ValueError(
                            f"FLUX.2 FP8 requires a scalar scale for {name}"
                        )

    return Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme=activation_schemes.pop(),
        ignored_layers=ignored_layers,
    )


def flux2_fp8_weights_iterator(
    paths: list[str], param_names_mapping: dict
) -> Generator[tuple[str, torch.Tensor], None, None]:
    mapper = get_param_names_mapping(param_names_mapping)
    for name, tensor in safetensors_weights_iterator(paths):
        qkv = re.fullmatch(r"double_blocks\.(\d+)\.(img|txt)_attn\.qkv\.(.+)", name)
        if qkv:
            block, modality, suffix = qkv.groups()
            projections = (
                ("to_q", "to_k", "to_v")
                if modality == "img"
                else ("add_q_proj", "add_k_proj", "add_v_proj")
            )
            if suffix in ("weight", "bias"):
                if tensor.shape[0] % 3:
                    raise ValueError(f"QKV rows must be divisible by three for {name}")
                parts = tensor.chunk(3, dim=0)
            elif suffix in ("input_scale", "weight_scale"):
                parts = (tensor.reshape(1),) * 3
            else:
                raise ValueError(f"Unsupported FLUX.2 QKV tensor {name}")
            for projection, part in zip(projections, parts):
                yield f"transformer_blocks.{block}.attn.{projection}.{suffix}", part
            continue

        target = mapper(name)[0]
        if name == "final_layer.adaLN_modulation.1.weight":
            first, second = tensor.chunk(2, dim=0)
            tensor = torch.cat((second, first), dim=0)
        if target.endswith((".input_scale", ".weight_scale")):
            partitions = 1
            if ".attn.to_qkv_mlp_proj." in target:
                partitions = 5
            elif ".linear_in." in target:
                partitions = 2
            tensor = tensor.reshape(1).expand(partitions).clone()
        yield target, tensor
