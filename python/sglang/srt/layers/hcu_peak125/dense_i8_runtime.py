"""Shape-specific gfx936 W8A8 dispatch using existing LightOp implementations."""
import os
from functools import lru_cache

import torch
from lightop import op

@lru_cache(maxsize=None)
def _gfx936(index):
    return torch.cuda.get_device_properties(index).gcnArchName.split(':', 1)[0] == 'gfx936'

def install_gdn_only():
    from lightop import gemm_ops
    previous = gemm_ops.triton_scaled_mm
    if getattr(previous, '_g18_dense', False):
        return
    report = os.getenv("G18_DENSE_I8_LOG_HITS", "1") == "1"
    seen = set()
    def optimized(a, b, scale_a, scale_b, out_dtype, bias=None, best_config=None):
        if (best_config is None and bias is None and out_dtype==torch.bfloat16
            and a.ndim==2 and (m:=a.shape[0]) in range(20,65,4) and a.shape[1]==2048 and b.shape==(2048,6144)
            and a.dtype==torch.int8 and b.dtype==torch.int8 and a.is_contiguous() and b.stride()==(1,2048)
            and scale_a.dtype==torch.float32 and scale_b.dtype==torch.float32
            and scale_a.shape==(m,1) and scale_b.shape==(6144,1) and scale_a.is_contiguous() and scale_b.is_contiguous()
            and a.is_cuda and a.device==b.device==scale_a.device==scale_b.device and _gfx936(a.device.index)):
            if report and (a.device.index, m) not in seen:
                seen.add((a.device.index, m))
                print(f"[G18 dense INT8] device={a.device.index} M={m} K=2048 N=6144 ASM9 stream_capturing={torch.cuda.is_current_stream_capturing()}",flush=True)
            return op.gemm_w8a8_smooth_asm(a,b,scale_a,scale_b,None,out_dtype,m,6144,2048,True,9)
        return previous(a,b,scale_a,scale_b,out_dtype,bias,best_config)
    optimized._g18_dense = True
    gemm_ops.triton_scaled_mm = optimized

def install_prefill_verified():
    """Use measured eager hipBLASLt shapes; preserve the previous GEMM elsewhere."""
    from lightop import gemm_ops
    from .prefill_verified_shapes import PREFILL_M_BY_N
    previous=gemm_ops.triton_scaled_mm
    if getattr(previous, '_g18_prefill', False):
        return
    report=os.getenv("G18_DENSE_I8_LOG_HITS", "1")=="1"
    seen=set()
    def optimized(a,b,scale_a,scale_b,out_dtype,bias=None,best_config=None):
        if (bias is None and best_config is None and out_dtype==torch.bfloat16
            and a.ndim==2 and b.ndim==2 and (m:=a.shape[0])>=4096
            and (n:=b.shape[1]) in PREFILL_M_BY_N and m in PREFILL_M_BY_N[n]
            and a.shape[1]==2048 and b.shape[0]==2048 and b.stride()==(1,2048)
            and a.dtype==b.dtype==torch.int8 and a.is_contiguous()
            and scale_a.dtype==scale_b.dtype==torch.float32
            and scale_a.shape==(m,1) and scale_b.shape==(n,1)
            and scale_a.is_contiguous() and scale_b.is_contiguous()
            and a.is_cuda and a.device==b.device==scale_a.device==scale_b.device
            and _gfx936(a.device.index) and torch.cuda.current_device()==a.device.index
            and not torch.cuda.is_current_stream_capturing()):
            ok,y=gemm_ops.hipblaslt_w8a8_gemm(a,b.T,scale_a,scale_b,m,n,2048,'NT',torch.bfloat16,None)
            if ok:
                if report and (a.device.index,m,n) not in seen:
                    seen.add((a.device.index,m,n))
                    print(f"[G18 dense INT8 prefill] device={a.device.index} M={m} K=2048 N={n} hipBLASLt eager",flush=True)
                return y
        return previous(a,b,scale_a,scale_b,out_dtype,bias,best_config)
    optimized._g18_prefill=True
    gemm_ops.triton_scaled_mm=optimized
