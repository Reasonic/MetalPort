# Queue and allocator checks

On the M5 use PyTorch 2.9.1, ONNX 1.22.0 and ONNX Runtime 1.23.2. Use the [MiniLM checkpoint](../round22/README.md). Keep the [round 37 package](../../evidence/round37/results.json) in `.cache/round38/before/metalport` for the baseline and historical scoring. The probe has a 30-second watchdog. It does not invoke the native timed event call that hung during development.

```sh
mkdir -p outputs/round38 evidence/round38
export PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH=.
PYTHONPATH=.cache/round38/before python -B validation/round38/measure.py before
for mode in source dynamic; do
  python -B validation/round38/measure.py "$mode"
  python -B validation/round38/interchange.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round38/tests.log 2>&1
python -B validation/round38/score.py
```

[Timing and ordering](measure.py) use a single real queue, eight matrix products and one addition per interval. [Interchange](interchange.py) exports a bias-free projection only, then compares ORT CPU with MPS using identical weights and 47 seeded rows. See [measurements](../../evidence/round38/results.json) and [rejections](../../tests/test_events.py).
