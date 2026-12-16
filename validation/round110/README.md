# Fused row loop validation

[Report](../../PERFORMANCE.md#fusing-tiled-row-loops) · [Samples](../../evidence/round110/results.json) · [Guard tests](../../tests/test_row_loop.py)

Use the [round 109 inputs](../round109/README.md) and its exact pre-fusion package at .cache/round110/before/metalport. The [comparison](compare.py) checks runtime digests before collecting results. It reuses the unchanged kernel extraction and classifier probes. The [byte check](verify.py) temporarily disables the fused shader in one arm on the same device. Both trials use the same input, offset, pitch, type and grid. Competitor import checks for this caller are recorded in [round 109](../../evidence/round109/results.json).

```sh
set -e
mkdir -p outputs/round110 evidence/round110
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round110/package/wheels
python -B -m zipfile -e .cache/round110/package/wheels/metalport-*.whl .cache/round110/unpacked
PYTHONPATH=.cache/round110/before python -B validation/round110/compare.py source before
python -B validation/round110/compare.py source after
python -B validation/round110/compare.py dynamic after
PYTHONPATH=.cache/round110/before python -B validation/round110/compare.py dynamic before
for mode in source dynamic; do python -B validation/round110/verify.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round110/tests.log 2>&1
PYTHONPATH=.cache/round110/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round110/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round110/wheel-tests.log 2>&1
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round110/native.py "$mode"
  PYTHONPATH=.cache/round110/unpacked .cache/round74/env/bin/python -B validation/round110/native.py "wheel-$mode"
done
python -B validation/round110/score.py
```
