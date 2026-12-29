# Qwen3.8-Flash on HCU — Empty verify shards

Skip local attention for zero-row TARGET_VERIFY on HIP when attention TP, CP and DCP are one and inputs are unscattered. IDLE retains its original behavior. The MLP and synchronization boundary still runs. This guard does not enable mixed scheduling.

Use this option only with Qwen3.8-Flash or Flash-Next on the DAS 0.5.18 release. Other checkpoints may share the Qwen4ExpForConditionalGeneration architecture. The option defaults to off.

Append this argument to your existing server launch command. If you already override the model configuration, merge the key into the same `text_config` object.

```sh
--json-model-override-args '{"text_config":{"qwen38_flash_empty_verify":true}}'
```

To disable it, remove the key or set it to `false` and restart the server.

## Reproduce on one HCU

From the repository root with the DAS runtime installed, run the synthetic regression without loading weights.

```sh
PYTHONPATH=python python3 test/registered/hcu/kernels/test_qwen38_empty.py
```

Run the optional eight-rank mixed-step check with `torchrun --standalone --nproc-per-node=8 test/registered/hcu/kernels/test_qwen38_empty.py` after exporting `PYTHONPATH=python`. It uses synthetic peers and a real all-reduce.
