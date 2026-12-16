# CuPy array and launch checks

[Results](../../evidence/round26/results.json) · [Coverage](../../COMPATIBILITY.md#checked-cupy-arrays) · [Performance](../../PERFORMANCE.md#cupy-pointwise-launches)

Use the [CuPy 14.2.0 source guide](https://github.com/cupy/cupy/blob/v14.2.0/docs/source/user_guide/kernel.rst) in `.cache/round26/kernel.rst`. The [fixture extractor](fixtures.py) verifies its SHA-256 and copies lines 194–204 without doctest prompts into a local module with the CuPy import. The unguarded addition example comes from the guide. A separate guarded multiply uses different indexing syntax, an explicit length and non-aligned sizes. The probes compare against independent NumPy references and native PyTorch MPS, with no CUDA hardware. Use the [round 25 runtime](../../evidence/round25/results.json) under `.cache/round26/before/metalport` to reproduce the original review findings. Use the previous checkpoint cache and isolated competitors from [round 25](../round25/README.md). The wheel should be built from a clean copy of the current module files, README, license and package metadata. It is a local development build.

```sh
set -e
export PYTORCH_ENABLE_MPS_FALLBACK=0
mkdir -p outputs/round26 evidence/round26
PYTHONPATH=.cache/round26/before python -B -P validation/round26/fixtures.py
for mode in source dynamic mpsify TorchDevice
do
  PYTHONPATH=".cache/compare/$mode:validation/round26:." python -B -P validation/round26/measure.py "$mode"
done
python -B validation/round25/run.py shimfirst:mpsify:reg_cuda shimfirst:TorchDevice:reg_cuda
python -B validate_real.py --device mps --placement source --tune-metal --wheel .cache/round26/package/wheels/metalport-0.15.0-py3-none-any.whl --out outputs/round26/six-source
python -B validate_real.py --device mps --placement dynamic --wheel .cache/round26/package/wheels/metalport-0.15.0-py3-none-any.whl --out outputs/round26/six-dynamic
python -B validation/round19/run.py coverage26:cuda,splat:source,dynamic
python -B -m unittest discover -s tests -v > outputs/round26/tests.log 2>&1
python -B validation/round26/score.py
```

Use a fresh directory for each replay. The score script requires the earlier outputs. Timings are synchronized milliseconds with native Torch first and the adapter second in each pair. Initial calls and transfers are separate. The median uses eight alternating measurements per route. The first and last output guards and numerical results are compared after the last native and translated calls. See the [array tests](../../tests/test_cupy.py) for copy policy, lifetime, aliasing, device boundaries, unsupported code and rejected launch checks.
