# Pinned host transfers

[Results](../../evidence/round77/results.json) · [Boundary tests](../../tests/test_pinned.py)

Use the [round 74](../round74/README.md) Python 3.12 environment and a copy of the round 76 runtime under .cache/round77/before/metalport. Keep the primary PyTorch 2.9.1 installation unchanged.

```sh
set -e
mkdir -p outputs/round77 evidence/round77
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round77/before python -B validation/round77/measure.py legacy-before
PYTHONPATH=.cache/round77/before .cache/round74/env/bin/python -B validation/round77/measure.py isolated-before
for mode in source dynamic; do
    python -B validation/round77/measure.py legacy-$mode
    .cache/round74/env/bin/python -B validation/round77/measure.py isolated-$mode
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round77/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round77/package/wheels
python -B -m zipfile -e .cache/round77/package/wheels/metalport-*.whl .cache/round77/unpacked
PYTHONPATH=.cache/round77/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round77/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round77/wheel-tests.log 2>&1
python -B validation/round77/score.py
```

The caller pins the source and allocates a pinned CPU destination before timing. The control uses direct MPS placement. Each trial submits both copies with non_blocking enabled and synchronizes before consuming the output. No concurrent transfer is inferred.
