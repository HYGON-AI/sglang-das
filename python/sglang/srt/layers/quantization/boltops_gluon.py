"""Dispatch compatible BF16 linear layers through BoltOPs."""

import logging
from functools import lru_cache

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)
_PROFILE = "DTYPE=bfloat16-OUT=bfloat16"


@lru_cache(maxsize=1024)
def _tuned_kernel(m, n, k, layout, device):
    from boltops.gemm.config import get_gemm_config

    try:
        config, tuned = get_gemm_config(
            "GEMM-A16W16",
            m, n, k,
            backend="gluon",
            layout=layout,
            profile=_PROFILE,
            arch=device.arch,
            cu_num=device.cu_count,
        )
    except (FileNotFoundError, KeyError):
        return None
    return config.get("kernel") if tuned else None


def prepare_gluon_weight(layer):
    from boltops.utility.arch_info import get_device_info

    from sglang.srt.runtime_context import get_schedule

    weight = layer.weight
    if (
        not weight.is_cuda
        or weight.dtype != torch.bfloat16
        or weight.ndim != 2
        or weight.numel() == 0
        or not weight.is_contiguous()
        or getattr(layer, "bias", None) is not None
    ):
        return
    m = get_schedule().chunked_prefill_size
    if m is None or m <= 0:
        return

    n, k = weight.shape
    device = get_device_info(weight.device)
    if _tuned_kernel(m, n, k, "TN", device):
        return
    if _tuned_kernel(m, n, k, "TT", device):
        # Keep the logical [N,K] tensor while packing the preferred layout once.
        weight.data = weight.data.t().contiguous().t()


@lru_cache(maxsize=256)
def _log_dispatch(m, n, k, layout, kernel):
    logger.info(
        "BoltOps %s BF16 M=%d N=%d K=%d layout=%s kernel=%s",
        "Gluon" if kernel else "Triton", m, n, k, layout, kernel or "selected by BoltOPs",
    )


def boltops_linear(x, weight, bias=None, out=None, *, tuned_only=False):
    from boltops.gemm import gemm_a16w16

    if (
        not x.is_cuda
        or x.ndim < 1
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or weight.device != x.device
        or weight.ndim != 2
        or torch.compiler.is_compiling()
        or (tuned_only and (bias is not None or not x.is_contiguous()))
    ):
        return None
    n, k = weight.shape
    if x.shape[-1] != k or x.numel() == 0 or n == 0:
        return None
    m = x.numel() // k
    if out is not None and (
        out.shape != (m, n)
        or not out.is_contiguous()
        or out.dtype != x.dtype
        or out.device != x.device
    ):
        return None
    if bias is not None and (
        bias.shape != (n,)
        or bias.dtype != x.dtype
        or bias.device != x.device
        or bias.stride() != (1,)
    ):
        return None
    if weight.stride() == (k, 1):
        layout = "TN"
    elif weight.stride() == (1, n):
        layout = "TT"
    else:
        return None

    log_shapes = envs.SGLANG_BF16_GEMM_LOG_SHAPES.get()
    kernel = None
    if bias is None and (tuned_only or log_shapes):
        from boltops.utility.arch_info import get_device_info

        kernel = _tuned_kernel(m, n, k, layout, get_device_info(x.device))
    if tuned_only and kernel is None:
        return None

    result = gemm_a16w16(
        x.contiguous().view(m, k),
        weight,
        bias=bias,
        dtype=x.dtype,
        out=out,
        backend="gluon" if tuned_only else "auto",
    )
    if log_shapes:
        _log_dispatch(m, n, k, layout, kernel)
    return result.view(*x.shape[:-1], n) if out is None else out
