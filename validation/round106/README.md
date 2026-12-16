# Terminal returns and pretrained activation transfer

[Report](../../PERFORMANCE.md#guarded-activation-transfer) · [Evidence](../../evidence/round106/results.json) · [Tests](../../tests/test_terminal_returns.py)

Use pycparser, the round 105 runtime under .cache/round106/before/metalport, the saved [Wan](../round82/README.md) and [HunyuanVideo](../round89/README.md) latents, [competitor checkouts](../round20/README.md) and [isolated native build](../round98/README.md). The [classifier probe](classify.py) reads the existing MobileNetV2 snapshot under .cache/ports/classify and .cache/ports/sailboat.png. Input digests are recorded in the results.

```sh
set -e
mkdir -p outputs/round106 evidence/round106
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round106/before python -B validation/round106/measure.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round106/measure.py "$mode"; done
for mode in source dynamic; do python -B validation/round106/classify.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round106/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round106/package/wheels
python -B -m zipfile -e .cache/round106/package/wheels/metalport-*.whl .cache/round106/unpacked
PYTHONPATH=.cache/round106/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round106/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round106/wheel-tests.log 2>&1
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round106/native.py "$mode"
  PYTHONPATH=.cache/round106/unpacked .cache/round74/env/bin/python -B validation/round106/native.py "wheel-$mode"
done
python -B validation/round106/score.py
```

The [probe](measure.py) creates two caller modules from the [local fixtures](fixtures.py). It checks the prior rejection and runs native clamp, the generated inline extension, CuPy RawKernel and Triton in rotated order. Timings in milliseconds exclude initial import and the first call, which are recorded separately. The Triton path also checks uncapped output and rejects invalid specialization values without changing the destination. Both GPU outputs and offset sentinels are checked. Video tensors provide operator inputs only.

The image classifier alternates native, inline and Triton paths in memory, restoring the original ReLU6 method after each forward. This transfer includes the whole model on one image. It does not expand the verified model count. The competitor checks import each project before Torch and stop at missing dependencies.
