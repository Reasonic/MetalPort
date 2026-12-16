# Triton specialization

Reuse the [pinned upstream sources](../round22/README.md) and [round 31](../../evidence/round31/results.json) module tree in `.cache/round32/before/metalport`. The [runner](measure.py) extracts the same definitions and compares both choices of LONG_INDEXING with independent PyTorch references. Each pair alternates order with identical data and fresh guard regions. Timings exclude input reset. The [tests](../../tests/test_specialization.py) cover a separate two-flag function and reject invalid alternatives before mutation. The scorer expects the historical test count.

```sh
mkdir -p outputs/round32 evidence/round32
export PYTORCH_ENABLE_MPS_FALLBACK=0
PYTHONPATH=.cache/round32/before python -B validation/round32/measure.py before
PYTHONPATH=. python -B validation/round32/measure.py source
PYTHONPATH=. python -B validation/round32/measure.py dynamic
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round32/tests.log 2>&1
python -B validation/round32/score.py
```
