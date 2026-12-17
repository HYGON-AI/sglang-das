"""hpre_kernel.py - S25 N1 candidate kernel (production H_pre scale order).

Proven on saved real input (N1_hpre/hpre_replay.json): bitwise-identical to
lightop.gemm_w8a8_smooth (0/134217728 differing elements), pow2 control clean,
speed equal to the S20 WIN H_seq tile. SPLIT_K=1 only.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def matmul_kernel_hpre(
    a_ptr, as_ptr, b_ptr, bs_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_asm,
    stride_bk, stride_bn,
    stride_bsn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """S20 WIN tile map + production H_pre epilogue: f32(acc) * f32(sa*sb)."""
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    as_ptrs = as_ptr + offs_am * stride_asm
    bs_ptrs = bs_ptr + offs_bn * stride_bsn
    a_scale = tl.load(as_ptrs, mask=offs_am < M, other=0.0)
    b_scale = tl.load(bs_ptrs, mask=offs_bn < N, other=0.0)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    # THE ONLY CHANGE vs the installed kernel: scale association order.
    c = (accumulator.to(tl.float32) * (a_scale[:, None] * b_scale[None, :])).to(c_ptr.dtype.element_ty)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)




def matmul_int8_hpre(a, a_scale, b, b_scale, out_dtype, config):
    """S25 N1 candidate: S20 WIN tile map with the production H_pre scale order.

    Isolated file per S25 (no installed file replaced); SPLIT_K is fixed at 1
    and any other config is refused (unknown territory -> caller falls back).
    """
    M, K = a.shape
    K2, N = b.shape
    assert K == K2 and config["SPLIT_K"] == 1
    c = torch.zeros((M, N), device=a.device, dtype=out_dtype)
    grid = (triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(N, config["BLOCK_SIZE_N"]), 1)
    matmul_kernel_hpre[grid](
        a, a_scale, b, b_scale, c,
        M, N, K,
        a.stride(0), a.stride(1),
        a_scale.stride(0),
        b.stride(0), b.stride(1),
        b_scale.stride(0),
        c.stride(0), c.stride(1),
        BLOCK_SIZE_M=config["BLOCK_SIZE_M"], BLOCK_SIZE_N=config["BLOCK_SIZE_N"],
        BLOCK_SIZE_K=config["BLOCK_SIZE_K"], GROUP_SIZE_M=config["GROUP_SIZE_M"],
        num_stages=config["num_stages"], num_warps=config["num_warps"],
    )
    return c


def try_wqb_hpre(a, b, scale_a, scale_b, out_dtype, bias=None):
    """Return None for contracts outside the verified M4096 projection."""
    import os

    if os.environ.get("SGLANG_HCU_WQB_HPRE", "0") != "1":
        return None
    if (
        torch.version.hip is None or not a.is_cuda
        or a.dtype != torch.int8 or b.dtype != torch.int8
        or a.ndim != 2 or b.ndim != 2
        or tuple(a.shape) != (4096, 1280)
        or tuple(b.shape) != (1280, 32768)
        or a.stride() != (1280, 1) or b.stride() != (1, 1280)
        or out_dtype != torch.bfloat16 or bias is not None
        or scale_a.dtype != torch.float32 or scale_b.dtype != torch.float32
        or tuple(scale_a.shape) != (4096, 1)
        or tuple(scale_b.shape) != (32768, 1)
        or scale_a.stride(0) != 1 or scale_b.stride(0) != 1
        or a.device != b.device or a.device != scale_a.device
        or a.device != scale_b.device
    ):
        return None
    device = torch.cuda.get_device_properties(a.device)
    if device.gcnArchName.split(":")[0] != "gfx938" or device.multi_processor_count not in (64, 72):
        return None
    config = dict(BLOCK_SIZE_M=256, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128,
                  GROUP_SIZE_M=8, SPLIT_K=1, num_stages=1, num_warps=8)
    return matmul_int8_hpre(a, scale_a, b, scale_b, out_dtype, config)
