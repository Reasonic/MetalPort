# Independent shared arrays

[Results](../../evidence/round79/results.json) · [Guard tests](../../tests/test_cuda_tiles.py) · [CUDA inputs](fixtures.py)

Use pycparser, the [round 71](../round71/README.md) saved 40-step Wan latent, pinned comparison environments and the round 78 runtime at .cache/round79/before/metalport. Keep the incoming checkpoint files unchanged.

```sh
set -e
mkdir -p outputs/round79 evidence/round79
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round79/before python -B validation/round79/measure.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round79/measure.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round79/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round79/package/wheels
python -B -m zipfile -e .cache/round79/package/wheels/metalport-*.whl .cache/round79/unpacked
PYTHONPATH=.cache/round79/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round79/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round79/wheel-tests.log 2>&1
python -B validation/round79/score.py
```

The control pads incomplete groups, reverses or rotates lanes and copies to the caller's output. Independent NumPy arithmetic checks the entire physical destination including guards. Each row gives direct MPS and translated Metal time in milliseconds, one initial call and seven synchronized warm samples. The saved latent exercises component transfer only. The comparison packages are tested at the same CuPy import.
