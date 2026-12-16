# FP32 arguments in tensor bindings

[Results](../../evidence/round92/results.json) · [Guard tests](../../tests/test_cuda_binding_scalars.py) · [Source fixtures](fixtures.py)

Use pycparser, the saved [Wan](../round82/README.md) and [HunyuanVideo](../round89/README.md) latents, the [pinned competitors](../round20/README.md) and the saved round 91 runtime under .cache/round92/before/metalport. The generated fixture combines CuPy RawKernel calls with a load_inline caller. Dynamic string arguments keep their review warnings and pass through the runtime checks.

```sh
set -e
mkdir -p outputs/round92 evidence/round92
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round92/before python -B validation/round92/measure.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round92/measure.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round92/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round92/package/wheels
python -B -m zipfile -e .cache/round92/package/wheels/metalport-*.whl .cache/round92/unpacked
PYTHONPATH=.cache/round92/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round92/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round92/wheel-tests.log 2>&1
python -B validation/round92/score.py
```

Each case compares direct PyTorch MPS, RawKernel and the inline and three-unit file wrappers in that order in the evidence. Timing order rotates and each path records one first call and five synchronized warm trials. NumPy checks all output elements after every trial. Inputs and guard values around the caller-owned RawKernel destination are verified separately. The inline wrapper allocates its own result. Grid-stride RawKernel launches use a single block, while inline launches use the checked covering grid. Only finite FP32 inputs were measured. The two model latents are reshaped and paired with shifted copies. These are operator checks and do not modify the video pipelines. The competitor environments both stop at the required CuPy import.
