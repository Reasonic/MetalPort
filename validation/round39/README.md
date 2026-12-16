# FP8 projections

Reuse the [round 22 models](../round22/README.md) and put the [round 38 snapshot](../../evidence/round38/results.json) in `.cache/round39/before/metalport` for the baseline. Use the corresponding round 39 runtime for historical scoring.

```sh
mkdir -p outputs/round39 evidence/round39
export PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH=.
PYTHONPATH=.cache/round39/before python -B validation/round39/baseline.py before
for mode in source dynamic; do
  python -B validation/round39/measure.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round39/tests.log 2>&1
python -B validation/round39/score.py
```

[Measure](measure.py) uses two real first-layer query weights, seeded activations, FP32 output and a separate CPU reference for each scale convention. Eight synchronized trials alternate with dense FP32 after warmup. Timing starts with already packed data. Byte counts describe logical storage, including decoded operands, and exclude allocator caches and workspace. See [evidence](../../evidence/round39/results.json) and [mixed formats and invalid inputs](../../tests/test_scaled_mm.py).
