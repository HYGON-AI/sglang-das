# Qwen3.8-Flash on HCU — Ordered HC mix

Use a fixed accumulation order for eligible HIP HC mixes with 1 to 16 rows, four groups, hidden size 2560 and rank 320. Existing kernel eligibility checks still apply. This controls one reduction and cannot guarantee end-to-end determinism.

Use this option only with Qwen3.8-Flash or Flash-Next on the DAS 0.5.18 release. Other checkpoints may share the Qwen4ExpForConditionalGeneration architecture. The option defaults to off.

Append this argument to your existing server launch command. If you already override the model configuration, merge the key into the same `text_config` object.

```sh
--json-model-override-args '{"text_config":{"qwen38_flash_ordered_hc":true}}'
```

To disable it, remove the key or set it to `false` and restart the server.

## Reproduce on one HCU

From the repository root with the DAS runtime installed, run the synthetic regression without loading weights.

```sh
PYTHONPATH=python python3 test/registered/hcu/kernels/test_qwen38_hc.py
```
