# Dense grouped-query decode with a long cache

[Report](../../PERFORMANCE.md#dense-grouped-query-decode) · [Evidence](../../evidence/round117/results.json) · [Guard tests](../../tests/test_dense_gqa.py)

**Decode audit** · The historical timing table predates [issue #6](../../benchmarks/community/REPORTS.md#m4-pro-timings-and-bf16-decode). The current harness separately checks every single-query layer against CPU FP64 in an untimed replay. Use the [updated recipe](../../benchmarks/community/README.md#earlier-1024-token-benchmark) to reproduce the comparison. Do not use a rejected native baseline.

**Before comparing BF16 generation**, run the [native causal attention check](../../benchmarks/community/README.md#earlier-1024-token-benchmark). [Issue #2](https://github.com/Reasonic/MetalPort/issues/2) reports incorrect implicit causal prefill on M5 Max with PyTorch 2.9.1. The CPU oracle checks decode only. Use `generate.py source --explicit-prefill` for a separate diagnostic report if the explicit mask passes. Keep this report separate from the default runs consumed by `score.py`.

Follow the [round 116 setup](../round116/README.md), including the local Qwen checkpoint, tokenizer and tagged README input. Save that runtime at .cache/round117/before/metalport. Use the [pinned adapter checkouts](../round20/README.md). Each invocation runs in a fresh process.

```sh
set -e
mkdir -p outputs/round117 evidence/round117
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round117/before python -B validation/round117/probe.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round117/compare.py "$mode"; done
for mode in source dynamic; do
  python -B validation/round117/probe.py "$mode"
  python -B validation/round117/generate.py "$mode"
  python -B validation/round117/paged.py "$mode" decode
  python -B validation/round117/paged.py "$mode" prefill
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round117/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round117/package/wheels
python -B -m zipfile -e .cache/round117/package/wheels/metalport-*.whl .cache/round117/unpacked
PYTHONPATH=.cache/round117/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round117/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round117/wheel-tests.log 2>&1
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round117/native.py "$mode"
  PYTHONPATH=.cache/round117/unpacked .cache/round74/env/bin/python -B validation/round117/native.py "wheel-$mode"
done
python -B validation/round117/score.py
```

The [allocation probe](probe.py) makes 13 calls per shape and precision, changing input offsets, initialized padding and allocation order. It rotates unmasked native GQA, native GQA with a shared boolean mask and checked GQA. The previous runtime uses dynamic placement. The native controls disable torch function overrides. The independent reference expands groups and computes softmax and the value product on CPU in FP64. The relative L2 threshold is 0.012.

The [adapter comparison](compare.py) runs the [same CUDA caller](callers/decode117.py) without source edits. TorchDevice redirects tensor constructors, so its CPU fixtures and reference are prepared before loading the adapter. All four input digests must agree for each case. Timings exclude placement and the first call. Report performance comparisons only where all ten output checks passed. The [page tests](paged.py) repeat the decode and prefill probes from earlier rounds.

The [model test](generate.py) clones one native prefill cache for each trial and varies the surrounding allocation order. Only the decode section is timed. The direct MetalPort path runs unmodified Transformers attention under dynamic placement or source placement with external SDPA enabled. Validation hooks select the explicit paged implementation, native masked control and CPU FP64 attention reference. Unmasked native runs outside MetalPort. The CPU reference uses the same BF16 model and native prefill on MPS, with only the attention computation moved to FP64 during decode. Repeatability checks compare every logit and every newly appended key and value against that path's first call. The [scorer](score.py) retains native failures for diagnosis.
