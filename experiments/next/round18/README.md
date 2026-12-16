# CUDA and Triton inference experiments

MetalPort v0.15 runs original BigVGAN and state-spaces Mamba entry points under MetalPort. [Results](../../../PERFORMANCE.md#custom-cuda-and-triton-kernels) separate the unmodified script trials from resident inference. Pretrained assets, third-party source and generated media stay outside the package.

## Pinned inputs

Use the [lock](lock.json). Save GitHub codeload archives under `.cache/round18` as `big.tgz` for [BigVGAN](https://github.com/NVIDIA/BigVGAN/tree/7d2b454564a6c7d014227f635b7423881f14bdac) and `mb.tgz` for [Mamba](https://github.com/state-spaces/mamba/tree/34076d664838588a3c97727b263478ab9f621a07). Put GitHub commit metadata alongside them under the corresponding JSON names. Verify digests and extract the regular files under `big` and `mb`, stripping the archive prefix with a data-only tar filter.

Save Hugging Face API metadata with blob digests for the pinned revisions as `voice.json`, `lm.json`, `other.json` and `tok.json`. Download only the files listed in the lock from the corresponding revision. The tokenizer does not need GPT-NeoX model weights.

| Metadata | Directory in the cache | Source |
| --- | --- | --- |
| voice | voice | [BigVGAN base, 22.05 kHz and 80 bands](https://huggingface.co/nvidia/bigvgan_base_22khz_80band/tree/760f0c694aba68b8c200dd52ffd3b4ecafa7028c) |
| lm | state-spaces/mamba-130m | [Mamba-130M](https://huggingface.co/state-spaces/mamba-130m/tree/c4dcd5d65dff7d0bff5a4c97e30d82e57190f1b0) |
| other | state-spaces/mamba-370m | [Mamba-370M](https://huggingface.co/state-spaces/mamba-370m/tree/b6c47221dc4908532cc9773d469d6b8cbe3f0762) |
| tok | EleutherAI/gpt-neox-20b | [GPT-NeoX tokenizer](https://huggingface.co/EleutherAI/gpt-neox-20b/tree/c292233c833e336628618a88a648727eb3dff0a7) |

Use the [earlier speech fixtures and competitor packages](../round15/README.md) and Python 3.13.9, torch 2.9.1, Transformers 4.57.3 and einops. The local deps directory contains isolated binary wheels for librosa 0.11.0, numba 0.61.2, llvmlite 0.44.0, soundfile 0.13.1, soxr 0.5.0.post1, audioread 3.0.1, msgpack 1.1.2 and pooch 1.8.2. Evaluation uses offline resolution and weights-only loading. Only run trusted model source. The benchmark verifies the source archives, individual modules and checkpoints before inference.

## Running the original scripts

From the MetalPort root with a local development install, use the source tree as the project root. The local HF directory layout is relative to the cache. Use a fresh output location on replay.

```sh
python -B experiments/next/round18/run.py prepare
cd .cache/round18
PYTORCH_ENABLE_MPS_FALLBACK=0 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 PYTHONPATH=deps:big metalport run --placement source --root big big/inference_e2e.py --checkpoint_file voice/bigvgan_generator.pt --input_mels_dir mels --output_dir audio-replay --use_cuda_kernel
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 PYTHONPATH=mb metalport run --placement source --root mb mb/benchmarks/benchmark_generation_mamba_simple.py --model-name state-spaces/mamba-130m --prompt "The capital of France is" --genlen 8 --topk 1
```

The scripts also run with dynamic placement. The 370M trial changes only the model name. The CUDA activation loader is validated by content, so keep the native files with the repository. Graph replay and CUDA event timing are unavailable. The reviewed decoder uses its existing eager implementation.

## Reproducing the measurements

Start from the MetalPort root. The commands reuse completed status files and must run sequentially on an idle Mac. The earlier `initial` trials in the evidence used the pre-adapter development runtime. Do not rerun that group using the current code. For a fresh replay without historical outputs, the scorer omits that group. The regression harness also requires the caches and baseline outputs for the previous 19 scripts.

```sh
python -B experiments/next/round18/run.py reference voice
python -B experiments/next/round18/run.py other
python -B experiments/next/round18/run.py defaults
python -B experiments/next/round18/run.py candidate
python -B experiments/next/round18/bench.py cpu
python -B experiments/next/round18/bench.py mps
python -B experiments/next/round18/score.py timing
python -B experiments/next/round18/heldout.py run
python -B experiments/next/round18/regress.py
```

The original CPU BigVGAN script omits its optional CUDA flag. For Mamba, the CPU reference uses the Transformers implementation with strict state loading from the original checkpoint. Its built-in loader translates the embedding key. The portable MPS controls load the same models before enabling each runtime. The kernel paths instead import the original CUDA-oriented models inside MetalPort. Timed Mamba calls reset the cache, consume a five-token prompt, and generate eight tokens greedily. The harness checks actual placement and compares all logits for the official GPU path against the script trace. Separate prompts test transfer without timing.
