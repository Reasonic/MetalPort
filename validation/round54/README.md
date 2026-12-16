# FastVideo FlashInfer backend on FastWan

Use the [pinned FastVideo source tree](https://github.com/hao-ai-lab/FastVideo/tree/4c41c999980f4597d768342d5be3dd7dcd5d25b9) at .cache/compare/official, the [FastWan transformer](https://huggingface.co/FastVideo/FastWan2.1-T2V-1.3B-Diffusers/tree/25e7ed7f41fd8ce2fdd108688c65e8caf0ce3aef/transformer) at .cache/ports/fastwan, the corresponding VAE at .cache/wan/vae and the [encoded sailboat prompt](../round51/README.md). Keep the round 53 runtime in .cache/round54/before/metalport.

```sh
mkdir -p outputs/round54 evidence/round54
export PYTHONPATH=.:.cache/t2v-env PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round54/before:.:.cache/t2v-env python -B validation/round54/run.py source > outputs/round54/before.log 2>&1
# The previous adapter rejects the 720-query, 512-key cross-attention.
for mode in source dynamic; do
    python -B validation/round54/run.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round54/tests.log 2>&1
python -B validation/round54/score.py
```

The runner copies three verified upstream files into an isolated namespace so importing the backend bypasses the distributed package initializer. A test-only TorchFunctionMode supplies BSHD tensors from the Diffusers transformer to FastVideo's unchanged FlashInferImpl.forward. Its actual flashinfer.prefill import is handled by MetalPort. The cuDNN branch remains unsupported. Full FastVideo startup, distributed workers, package installation and an unmodified application entry point are outside this experiment.

The dense FastWan control uses the same three-step sampling rule as wan_trials.sample. Both routes omit exactly the 60 compressed-attention gate parameters unused by the dense Diffusers model. Weights stay unchanged. Timings include all three denoising steps and FP32 VAE decode. The first invocation is separate from three alternating synchronized trials. The reference uses the original SDPA backend within the same MetalPort session. Output copies and setup are excluded. This experiment is independent of the optimized MLX FastWan port.
