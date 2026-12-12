"""Install the validated gfx936 dense GEMM dispatch wrappers."""


def install_bench_kernels():
    from .dense_i8_runtime import install_gdn_only, install_prefill_verified

    install_gdn_only()
    install_prefill_verified()
