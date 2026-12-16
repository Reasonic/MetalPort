# Grid-stride CUDA loops

The [kernels](fixtures.py) use two common forms of a grid-stride loop. Previously neither passed the CUDA parser. They are synthetic FP32 examples with no project-specific identifiers in the translator. Use pycparser, NumPy, PyTorch 2.9.1 and the round 57 runtime at .cache/round58/before/metalport.

```sh
mkdir -p outputs/round58 evidence/round58
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round58/before python -B validation/round58/measure.py before
for mode in source dynamic mpsify TorchDevice; do
    python -B validation/round58/measure.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round58/tests.log 2>&1
python -B validation/round58/score.py
```

The one-thread grid covers 65,541 values. Other grids have excess lanes or need several iterations. Results compare exact dyadic FP32 inputs against NumPy and native MPS. An offset output view checks the boundary sentinels. Timing arrays list native first and the CuPy caller second. The output view can incur a temporary copy. The first invocation is reported separately from six alternating, synchronized repetitions. This does not test NVRTC, CUDA hardware or a model.
