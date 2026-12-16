# Multi-file CUDA tensor extensions

This [fixture](fixtures.py) links two pointwise functions with a separate reduction using a single binding file. Declaration order, Python export order, CUDA file order and kernel argument order differ. The [test module](../../tests/test_multi_binding.py) includes duplicate exports, unresolved symbols, extra definitions, wrong flags, modified launches and invalid units. The previous loader rejected the four-file package.

Use the round 52 runtime snapshot at .cache/round53/before/metalport. Run with PyTorch 2.9.1, NumPy, pycparser and the usual suite dependencies.

```sh
mkdir -p outputs/round53 evidence/round53
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round53/before:. python -B validation/round53/measure.py before
for mode in source dynamic mpsify TorchDevice; do
    python -B validation/round53/measure.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round53/tests.log 2>&1
python -B validation/round53/score.py
```

The comparison uses bounded, binary-exact FP32 inputs to retain exact block sums across different reduction orders. It checks all outputs against an independent CPU tree and native MPS operations. Results list native first and generated Metal second. The first call includes any shader setup. The next eight trials alternate order and synchronize both boundaries. These are synthetic extensions. They do not exercise a CUDA compiler or an entire model.

Competitor preflight checks the identity of the imported loader and whether PyTorch has a CUDA toolkit root. It stops before requesting a CUDA build on macOS.
