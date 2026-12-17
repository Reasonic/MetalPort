# Compare your machine

[Example M5 report](../../evidence/community/m5.md) · [Individual measurements](../../evidence/community/m5.json) · [Benchmark code](../../metalport/benchmark.py)

The benchmark command ships in v0.23. The example report was recorded before the version bump and shows 0.22.0. Its runtime hash matches the v0.23 wheel.

## Quick test

From a trusted checkout with Python 3.11 or newer, install MetalPort and run the test.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.9.1' .
metalport benchmark --output my-machine.json
```

Close other GPU workloads and plug in your laptop. Use a fresh filename each time. For more confidence, run three times and compare the middle result for each row. Report the power mode if you changed it.

Paste the generated Markdown into a [new issue](https://github.com/Reasonic/MetalPort/issues/new) and attach the matching JSON. Check the files before posting. They include hardware, software, code hashes, timings and numerical errors. Neither file needs your username, hostname, paths, model inputs or credentials. No data is sent anywhere by the command.

On Apple silicon, each row compares native PyTorch MPS with the MetalPort compatibility path on the same GPU. The quick test also accepts `--device cuda` on a machine with a CUDA build of PyTorch, or `--device cpu` for a single-thread CPU reference. These two modes show only native PyTorch. Automatic device selection requires a GPU.

### What the numbers measure

- Seed 108, batch size one for vision and attention, FP32, inference mode, no model downloads. Vision runs four residual 3×3 convolutions at 64 channels and 128×128 pixels. The feed-forward layer projects 512 tokens from 1,536 to 4,096 channels and back with GELU. Attention uses 1,024 tokens and eight 64-dimensional heads.
- Inputs originate on CPU. MetalPort moves them with `.cuda()` and uses its FlashAttention adapter for attention. Input transfers and session setup happen before timing. Each path gets five warmups, then 21 synchronized calls. The table shows median milliseconds. JSON adds the 90th percentile, every sample and the final output’s relative L2 error against CPU. A wrong device, shape or dtype, nonfinite error or error above 0.001 fails the test.
- The CLI disables automatic MPS fallback and requests FP32 without TF32 on CUDA. Compare the same suite, route, PyTorch version and runtime hash where possible. Differences of a few percent may be noise. These small tests measure operation latency. Use the video recipe to measure whole-video speed.

## FastWan on Apple silicon

Complete the [FastWan installation and weights setup](../../RUNNERS.md#fastwan-video-generation) first. From that checkout and environment, run the following command.

```sh
python -m metalport benchmark --fastwan --output video.json
```

This adds one fresh 832×480 render, 81 frames at 16 fps, seed 108, the fixed sailboat prompt, three denoising steps, full FP16 MLX attention and the lightweight TAEHV decoder. Each run keeps a video and a detailed local log in `outputs/` and three latents in `.cache/ports/community-*/`. Share just `video.md` and `video.json`. The latter includes a prompt hash and video checksum. Hardware and encoder versions can change output bytes.

The [M5 sample](../../evidence/community/m5.json) took **91.73 seconds** in total, including **73.16 seconds** for denoising. The video timer starts after imports. It includes text encoding without prompt reuse, model loading, all three steps, checkpoint writes, decoding and video export. Verification and the synthetic suite are separate. Compare denoising time to isolate GPU-heavy work from startup and disk effects. Check the MLX version and fused rotary flag too. The fused path has a [device-specific validation gate](../../metalport/mlx_rotary.py). An M5 Max may take a different path than this M5.

### Comparing video results

Use the same [FastWan checkpoint](https://huggingface.co/FastVideo/FastWan2.1-T2V-1.3B-Diffusers), prompt, seed, resolution, frame count, steps, precision, attention path and decoder. Check the runner hash and cache settings. Compare total time with total time or denoising with denoising. If any of these settings differ, report each result separately.

### Optimization checks on the 10-core M5 with 32 GB

Replay the first real denoising block with `python benchmarks/community/block.py outputs/block.json` after the FastWan setup. The [instrumented pass](../../evidence/community/block-m5.json) spent 526 ms of 790 ms in self-attention. The table uses separate uninstrumented runs, with one warmup and five timed calls per variant in rotating order.

| First block | Median | Relative L2 change from dense |
| --- | ---: | ---: |
| Dense FP16 | 778 ms | Reference |
| Joined queries | 769 ms | Exact |

Both layouts use every key and value and produced identical output for this block.

[Four complete renders](../../evidence/community/render-m5.json) produced identical SHA-256 hashes for each saved latent and the MP4. Joined queries took 71.91 seconds denoising versus 71.51 seconds for the baseline and used more memory. Use `--cache-prompt` with [the standalone runner](../../RUNNERS.md#fastwan-video-generation) when iterating on one prompt. The first run spent 8.075 seconds encoding text, the next spent 0.0053 seconds restoring it. These timings cover only the text stage. Model loading varied between runs.

### Separate compiler startup check

With the [persistent compiler cache](../../GUIDE.md#experimental-compiler), the [GPT Ladder transfer test](../transfer/README.md) took 6.32 seconds on its first 11-token inference with a fresh worker cache and 48 ms on the same input in a second process. Both processes used the local offline Triton worker configuration. The subsequent 37-token calls took 22 and 20 ms. [Output hashes matched](../../evidence/community/ladder-cache.json) at both lengths. This single pair measures startup savings with that worker, which includes launching a container. FastWan does not use it.
