# Compiling a restricted CUDA C subset

[Measurements](../../evidence/round31/results.json) · [Three source fixtures](fixtures.py) · [Negative cases](../../tests/test_cuda_subset.py)

Use the optional `cuda-source` dependencies, [round 30](../../evidence/round30/results.json) snapshot at `.cache/round31/before/metalport` and [pinned competitor imports](../round20/README.md). Each fresh process imports the same literal CuPy launch modules. There are no CUDA hardware results. The inputs are synthesized from seed 108. Native PyTorch uses ordinary tensor expressions and the compiled path writes to caller-allocated output. The timing arrays are ordered native first and MetalPort second. Each case alternates order for eight synchronized calls after a first call recorded separately.

```sh
mkdir -p outputs/round31 evidence/round31
export PYTORCH_ENABLE_MPS_FALLBACK=0
PYTHONPATH=.cache/round31/before python -B validation/round31/measure.py before
for mode in source dynamic mpsify TorchDevice; do
  PYTHONPATH=".cache/compare/$mode:." python -B validation/round31/measure.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round31/tests.log 2>&1
python -B validation/round31/score.py
```

The scorer checks the historical suite size. The older two-input shortcut still uses Torch. Unrecognized source and launch arrangements must stay outside the generated shader.
