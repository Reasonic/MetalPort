# Shared transpose tiles

Use a fresh output directory and [the previous module snapshot](../../evidence/round47/results.json) under `.cache/round48/before/metalport` for historical controls. Use PyTorch 2.9.1, NumPy, safetensors and the optional CUDA source parser. Reuse the [competitor checkouts](../round20/README.md) and [MiniLM](../round22/README.md) model. The [FastWan snapshot](https://huggingface.co/FastVideo/FastWan2.1-T2V-1.3B-Diffusers/tree/25e7ed7f41fd8ce2fdd108688c65e8caf0ce3aef/transformer) file `diffusion_pytorch_model.safetensors` goes under `.cache/ports/fastwan`. The runner checks both weight digests before opening the tensors.

```sh
mkdir -p .cache/round48 outputs/round48 evidence/round48
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
for task in measure features; do
  PYTHONPATH=.cache/round48/before python -B "validation/round48/$task.py" before
  for mode in dynamic source; do
    python -B "validation/round48/$task.py" "$mode"
  done
done
for mode in mpsify TorchDevice; do
  python -B validation/round48/measure.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round48/tests.log 2>&1
python -B validation/round48/score.py
```

[Three CUDA fixtures](fixtures.py) use square tiles with 8, 16 and 32 lanes per side, with and without a padding column. [Measurement](measure.py) covers seven shapes each. Test the first and final result exactly against NumPy. Native MPS uses a transposed copy, addition or subtraction into the same destination, reset to NaN outside timing. The first call is separate from eight synchronized alternating samples. Shader compilation can be reused within a placement. mpsify and TorchDevice stop at the CuPy import.

The [held-out kernel](features.py) adds bias inside a padded shared-memory transpose on MiniLM and FastWan query projections. It uses pretrained weights with seeded inputs. The operator measurement excludes projection and device transfer. Check against both a CPU addition on the same projection and a separate CPU projection. This is a layer test. Neither complete model inference nor NVIDIA execution was measured. [Rejections and offset tests](../../tests/test_shared_transpose.py) and [raw data](../../evidence/round48/results.json).
