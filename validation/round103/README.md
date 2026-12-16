# Paired CUDA and Triton arithmetic

[Measurements](../../evidence/round103/results.json) · [Report](../../PERFORMANCE.md#cross-checking-generated-source) · [Domain tests](../../tests/test_vector_math.py)

Use the [compiler prerequisites](../round97/README.md), the saved round 102 runtime under .cache/round103/before/metalport and the [pinned competitor checkouts](../round20/README.md).

```sh
set -e
mkdir -p outputs/round103 evidence/round103 .cache/round103/inputs
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round103/before python -B validation/round103/compare.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round103/compare.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round103/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round103/package/wheels
python -B -m zipfile -e .cache/round103/package/wheels/metalport-*.whl .cache/round103/unpacked
PYTHONPATH=.cache/round103/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round103/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round103/wheel-tests.log 2>&1
python -B validation/round103/score.py
```

The [generator](programs.py) uses seed 103731. The [runner](compare.py) records paths in order of native MPS, Triton, RawKernel and inline extension. The first call is separate. Each path then has four synchronized trials with rotating order. Both the first and last values are compared to CPU FP64. The input vectors are preserved, and caller-owned output views have guard regions in half the cases. Compiler rejection tests perturb the launch ceiling, CUDA index and bound and Triton address and mask. No input comes from a model or a private prompt.
