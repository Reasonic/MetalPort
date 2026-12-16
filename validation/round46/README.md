# CUDA block reductions

Run offline on Apple silicon with PyTorch 2.9.1, NumPy, safetensors and the optional CUDA parser. Historical comparisons and scoring need a copy of the [previous runtime](../../evidence/round45/results.json) in `.cache/round46/before/metalport`. Use the [competitor checkouts](../round20/README.md), [FastWan transformer](../round45/README.md) and [Qwen checkpoint](../round22/README.md). The transfer script checks both model digests. Use separate processes for each placement and control.

```sh
mkdir -p .cache/round46 outputs/round46 evidence/round46
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
for task in measure features; do
  PYTHONPATH=.cache/round46/before python -B "validation/round46/$task.py" before
  for mode in source dynamic; do
    python -B "validation/round46/$task.py" "$mode"
  done
done
for mode in mpsify TorchDevice; do
  python -B validation/round46/measure.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round46/tests.log 2>&1
python -B validation/round46/score.py
```

[Five FP32 kernels](fixtures.py) use static blocks of 64, 128 or 256 threads. The [runner](measure.py) compares the first and last outputs to a NumPy tree that pairs the two halves of each block at each step. It also checks both paths against FP64 reductions of FP32 inputs after products and padding. Compare finite inputs only. The MPS control concatenates any required padding and reuses the same destination, reset to NaN outside timing. Both paths synchronize before and after each call. First calls are separate from eight alternating trials per shape. Shader caches may be warm on later shapes. The mpsify and TorchDevice checks stop at the first fixture's CuPy import.

The [held-out kernel](features.py) computes partial sums of squares on the M5. PyTorch combines them to apply RMS normalization with epsilon 1e-6. FastWan uses a pretrained query projection of seeded hidden states and Qwen uses the first 1,027 embedding rows. Compare native MPS RMS normalization and the translated composition against a CPU FP64 formula. Projection, loading and wrapping device tensors are outside timing. These are layer tests using internal MetalPort tensor wrappers. They do not validate CuPy pointer interchange, complete models, or CUDA hardware.

[Rejection and canary tests](../../tests/test_cuda_reduction.py) · [Raw measurements](../../evidence/round46/results.json)
