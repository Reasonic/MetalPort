# Direct constant padding and signed cropping

[Evidence](../../evidence/round81/results.json) · [Boundary tests](../../tests/test_cuda_guards.py)

Use the [round 71](../round71/README.md) Wan latent and unchanged round 80 runtime in .cache/round81/before/metalport. All controls use identical input values and CPU constant padding as an independent check.

```sh
set -e
mkdir -p outputs/round81 evidence/round81
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round81/before python -B validation/round81/measure.py before
for mode in source dynamic; do python -B validation/round81/measure.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round81/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round81/package/wheels
python -B -m zipfile -e .cache/round81/package/wheels/metalport-*.whl .cache/round81/unpacked
PYTHONPATH=.cache/round81/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round81/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round81/wheel-tests.log 2>&1
python -B validation/round81/score.py
```

Each new result records the first invocation and five synchronized warm samples. The old runtime is checked once for correctness. No speed comparison is assigned to incorrect output.
