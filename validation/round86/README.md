# Named launches and constant Triton branches

[Results](../../evidence/round86/results.json) · [Guard tests](../../tests/test_static_geometry.py) · [Source fixtures](fixtures.py)

Use pycparser, the [round 82](../round82/README.md) 20-step Euler Wan latent and [round 84](../round84/README.md) uncompressed Q projection sample, pinned comparison environments and the round 85 runtime at .cache/round86/before/metalport. Keep the incoming checkpoint files unchanged.

```sh
set -e
mkdir -p outputs/round86 evidence/round86
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round86/before python -B validation/round86/measure.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round86/measure.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round86/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round86/package/wheels
python -B -m zipfile -e .cache/round86/package/wheels/metalport-*.whl .cache/round86/unpacked
PYTHONPATH=.cache/round86/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round86/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round86/wheel-tests.log 2>&1
python -B validation/round86/score.py
```

Each sample compares a direct MPS tensor expression with a checked wrapper or a specialized loop, in that order in the evidence. The two paths alternate timing order. Each records its initial call and seven synchronized warm trials in milliseconds. Direct controls return the computed value, while Triton writes to caller-owned storage. NumPy checks output values and input preservation. Triton output guard regions are checked separately. The flat Wan latent and HunyuanVideo projection are operator inputs. The comparison packages encounter the missing Triton dependency before executing these kernels. No native CUDA compiler runs.
