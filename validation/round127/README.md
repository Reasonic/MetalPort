# Tiled attention on the M5

[Results](../../PERFORMANCE.md#tiled-prefill-and-fused-decoding) · [Python routing](../../metalport/tiled.py) · [Metal kernel](../../metalport/tiled.metal) · [Edge cases](../../tests/test_tiled_attention.py)

## Try it

Use Python 3.13 on an Apple M5. Start in the repository root. These first commands need no model weights.

```sh
set -e
python -m pip install 'torch==2.9.1' 'numpy==2.2.6' '.[compiler]'
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0
mkdir -p outputs/attention
python -m metalport benchmark --decode --output outputs/attention/default.json
METALPORT_TILED_ATTENTION=1 python -m metalport benchmark --decode --output outputs/attention/tiled.json
python validation/round127/attention.py outputs/attention/routes.json
python -m unittest discover -s tests -p test_tiled_attention.py
```

The default selects eligible masked, windowed and block-sparse cases and fused rotary cache updates. Set `METALPORT_TILED_ATTENTION=1` to also try unmasked dense attention. Use `0` to disable the new routes. The official comparison tool checks the runtime hash and accepts default settings. Compare the two local reports directly for the override. Other Apple GPUs retain their previous implementations while the SIMD lane mapping and speed thresholds are unverified.

## Measurements

[Attention cases](attention.py) rotate the order of native PyTorch, the previous route with the new kernels disabled, and the candidate. Each of six rounds uses three warmups and either seven timed calls through 1,024 tokens or three at longer lengths. Every call synchronizes the GPU. The report gives the median of trial medians. Each trial checks its final output for finite values and compares 33 evenly spaced query positions with CPU FP64. The relative L2 limits are 0.00001 for FP32, 0.001 for FP16 and 0.006 for BF16. The unit tests also compare entire small tensors, empty rows, tails, unequal lengths, grouped heads, and nontrivial masks.

The prefill inputs use one batch, eight heads and width 64. The sliding window contains the current key and up to 127 earlier keys. The sparse test uses 64-token blocks with the current and first block visible. Native SDPA receives an equivalent precomputed dense mask. MetalPort receives a compressed list of block indices. Timings include metadata checks and output layout conversion. At 64 tokens both MetalPort settings fall back to the earlier implementation.

[Cache cases](../../evidence/round127/paired.json) compare the same FlashAttention cache API with the new fused path disabled and enabled. The 13 calls per timed trial rotate one query, append one key and value and attend to the complete prefix. Each trial repeats the same append position. The final output and both complete caches must be bitwise identical. Precision, head dimensions and both rotary conventions vary across 12 cases.

## Pretrained models

Review each checkpoint's terms before downloading. The [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) and [Gemma 3](https://huggingface.co/unsloth/gemma-3-270m-it) tests use pinned data from [ports.lock.json](../../ports.lock.json) and installed Transformers classes. No remote Python runs.

```sh
python -m pip install 'transformers==4.57.3' 'tokenizers==0.22.1'
python fetch_ports.py qwen llama gemma
export HF_HUB_OFFLINE=1
python validation/round127/language.py outputs/attention/language.json qwen llama gemma
python validation/round126/decode.py outputs/attention/decode.json
```

[Prompt processing](language.py) runs 1,024 tokens in FP32, with no cache, and keeps logits for the final eight positions. Each model uses the same inputs and weights in three modes with alternating order. The first round warms each mode. The median covers five more rounds. The test checks all eight top token choices and relative logit error below 0.0001 versus native MPS on each pass. The [separate Qwen decode benchmark](../round126/README.md) begins with a filled 4,096-token cache.

## Image and video checks

- Use the [SDXL Turbo setup](../round43/README.md) and its CPU and native references. Run `python validation/round43/generate.py native-127`, `METALPORT_TILED_ATTENTION=1 python validation/round43/generate.py dynamic-127` and `python validation/round43/generate.py dynamic-auto-127`. Each run uses one warmup and three measured images. Compare the default and opt-in tensors against the native reference.
- Follow the [HunyuanVideo setup](../round89/README.md). Use `python validation/round89/video.py dynamic 224x384x17x2 89` and repeat with `native`. Compare hashes of the four predictions and final latent. This short check exercises two guided steps without decoding.
- With the [FastWan prerequisites](../../RUNNERS.md#fastwan-video-generation), run `python validation/round127/fastwan.py outputs/attention/fastwan.json`. This compares full-token scheduling options on a captured first denoising block at 480p with 32,760 tokens. It rotates five modes for five rounds after warmup. Every output must match the baseline to qualify for use. The [community render](../../evidence/round127/m5.md) runs all three steps and exports the video using the existing MLX schedule.
