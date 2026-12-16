# Multi-stage shared arrays

[Results](../../evidence/round85/results.json) · [Guard tests](../../tests/test_cuda_phases.py) · [CUDA inputs](fixtures.py)

Use pycparser, the [round 82](../round82/README.md) 20-step Euler Wan latent and [round 84](../round84/README.md) uncompressed Q projection sample, pinned comparison environments and the round 84 runtime at .cache/round85/before/metalport. Keep the incoming checkpoint files unchanged.

```sh
set -e
mkdir -p outputs/round85 evidence/round85
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round85/before python -B validation/round85/measure.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round85/measure.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round85/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round85/package/wheels
python -B -m zipfile -e .cache/round85/package/wheels/metalport-*.whl .cache/round85/unpacked
PYTHONPATH=.cache/round85/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round85/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round85/wheel-tests.log 2>&1
python -B validation/round85/score.py
```

The control uses explicit concatenation for tails, then rotation, reversal and arithmetic on the same MPS tensors. Every repeat checks the original array and guard values after synchronization. The two real input buffers are flattened, paired with a shifted copy and used only as operator inputs. Independent NumPy arithmetic checks the entire physical destination including guards. Each row gives direct MPS and translated Metal time in milliseconds, one initial call and seven synchronized warm samples. The saved latent exercises component transfer only. The comparison packages are tested at the same CuPy import.
