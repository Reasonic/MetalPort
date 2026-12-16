# Rectangular CUDA launches

Use a fresh output directory and [the previous module snapshot](../../evidence/round44/results.json) under `.cache/round45/before/metalport` for historical controls. Use PyTorch 2.9.1, NumPy, safetensors and the optional CUDA source parser. Reuse the [competitor checkouts](../round20/README.md) and [MiniLM](../round22/README.md) model. The [FastWan snapshot](https://huggingface.co/FastVideo/FastWan2.1-T2V-1.3B-Diffusers/tree/25e7ed7f41fd8ce2fdd108688c65e8caf0ce3aef/transformer) file `diffusion_pytorch_model.safetensors` goes under `.cache/ports/fastwan`. The runner checks both weight digests before opening the tensors.

```sh
mkdir -p .cache/round45 outputs/round45 evidence/round45
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
for task in measure features; do
  PYTHONPATH=.cache/round45/before python -B "validation/round45/$task.py" before
  for mode in dynamic source; do
    python -B "validation/round45/$task.py" "$mode"
  done
done
for mode in mpsify TorchDevice; do
  python -B validation/round45/measure.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round45/tests.log 2>&1
python -B validation/round45/score.py
```

[Four CUDA fixtures](fixtures.py) cover per-axis guards, broadcast reads, transposed loads and stores. The [measurement harness](measure.py) checks each against NumPy and native PyTorch MPS on seven shapes. Destinations are reset to NaN outside timing. Each path gets a separate first call and eight synchronized, alternating samples per shape. Compilation can be reused in the same process. The competitor check ends on a missing CuPy import. It does not test their general matrix performance.

The [held-out operator](features.py) adds query biases while transposing the output of a pretrained FP32 projection on seeded hidden states. This uses MetalPort's internal tensor wrapper to avoid host copies in the timed region. Projection and data preparation are outside timing. Compare the operator exactly with a CPU addition on the same projection and report the difference against a full CPU projection separately. The diagnostic does not modify the original checkpoints, run whole models, or establish a CuPy pointer interchange contract. [Negative cases and offset tests](../../tests/test_cuda_plane.py) and [raw results](../../evidence/round45/results.json).
