# Qwen3.8-Flash on HCU — Exact overflow selection

For the compressed HIP QSA indexer with 512 selected blocks, rescan an overflowing cutoff bucket using FP32 keys. The output order and tie choice remain unspecified. Concentrated long rows may cost more. This targets the in-tree JIT. Check for third-party kernel overlays before comparing results.

Use this option only with Qwen3.8-Flash or Flash-Next on the DAS 0.5.18 release. Other checkpoints may share the Qwen4ExpForConditionalGeneration architecture. The option defaults to off.

Append this argument to your existing server launch command. If you already override the model configuration, merge the key into the same `text_config` object.

```sh
--json-model-override-args '{"text_config":{"qwen38_flash_exact_topk":true}}'
```

To disable it, remove the key or set it to `false` and restart the server.

## Reproduce on one HCU

From the repository root with the DAS runtime installed, run the synthetic regression without loading weights.

```sh
PYTHONPATH=python python3 test/registered/hcu/kernels/test_qwen38_qsa.py
```
