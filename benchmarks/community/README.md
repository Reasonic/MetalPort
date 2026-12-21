# Compare your machine

[M5 on PyTorch 2.9.1](../../evidence/community/selection/m5.md) · [M5 on PyTorch 2.14.0](../../evidence/community/selection/m5-2.14.0.md) · [M5 on PyTorch 2.15.0](../../evidence/community/selection/m5-2.15.0.md) · [Side-by-side timings](../../PERFORMANCE.md#current-m5-benchmark) · [Benchmark code](../../metalport/benchmark.py)

The comparison tool matches both the MetalPort runtime SHA-256 and the PyTorch version. The current 0.33 development build has [2.9.1](../../evidence/community/selection/m5.json), [2.14.0](../../evidence/community/selection/m5-2.14.0.json) and [2.15.0](../../evidence/community/selection/m5-2.15.0.json) references for the quick and grouped attention tests. FastWan was measured in the 2.9.1 environment. When a matching video reference is unavailable, the tool still compares the other workloads.

The version label now follows the imported checkout even if a different wheel is installed. Use the runtime hash to distinguish revisions with the same version label. The archived v0.28 and v0.29 reports preserve their original stale labels of 0.27.0 and 0.28.0. Their runtime hashes match the linked release tags.

Earlier references include the [previous full benchmark](../../evidence/ptx/full-community.md), an [earlier 0.33 development build](../../evidence/round134/m5.md), [v0.32](../../evidence/round133/m5.md), the [v0.31 benchmark wheel](../../evidence/round132/m5.md), [v0.30](../../evidence/round131/m5.md), [v0.29](../../evidence/round130/m5.md), [v0.28](../../evidence/round129/m5.md), [v0.27](../../evidence/round128/m5.md), [v0.26](../../evidence/round127/m5.md), [v0.25](../../evidence/round126/m5.md), the [previous development build](../../evidence/round125/m5.md), [v0.24](../../evidence/round124/m5.md) and [v0.23](../../evidence/community/m5.md).

[Community reports](REPORTS.md) cover M4 Pro, M5 Max and M5 Ultra, including how to try FastWan fusion and check Qwen3-VL decode. These results are separate from the runtime-matched M5 comparison.

## Validate Apple silicon

Use `metalport benchmark --validate-hardware --output my-mac.json` for a model-free check. The [hardware matrix](HARDWARE.md) tracks M1 through M5, explains each check and shows how to compare reports. Automatic timing decisions are specific to each process.

## Quick test

From a trusted checkout with Python 3.11 or newer, install MetalPort and run the test.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.9.1' .
metalport benchmark --output my-machine.json
python benchmarks/community/compare.py my-machine.json
```

The [comparison tool](compare.py) reads the matching [official M5 report](../../PERFORMANCE.md#current-m5-benchmark) from your checkout. It runs offline and compares each path separately. A result of **20% less time** means your Mac finished in 80 ms when the M5 took 100 ms. Each percentage uses the M5 time as the denominator. These are observations on two setups. Software versions, thermal conditions and background activity can affect them.

The quick comparison requires MPS, the same suite, precision, seed, warmup and sample counts, shapes, PyTorch version and MetalPort runtime hash. CPU and CUDA reports remain useful as standalone references. For video, the tool also checks the model, recipe, settings, prompt hash, runner hash, MLX version, query layout and rotary path. If the video settings differ, it skips the video comparison and still prints the quick results.

Close other GPU workloads and plug in your laptop. Use a fresh filename each time. For more confidence, run three times and compare the middle result for each row. Report the power mode if you changed it.

Paste the generated Markdown into a [new issue](https://github.com/Reasonic/MetalPort/issues/new) and attach the matching JSON. Check the files before posting. They include hardware, software, code hashes, timings and numerical errors. Neither file needs your username, hostname, paths, model inputs or credentials. No data is sent anywhere by the command.

On Apple silicon, each row compares native PyTorch MPS with the MetalPort compatibility path on the same GPU. The quick test also accepts `--device cuda` on a machine with a CUDA build of PyTorch, or `--device cpu` for a single-thread CPU reference. These two modes show only native PyTorch. Automatic device selection requires a GPU.

### What the numbers measure

- Seed 108, batch size one for vision and attention, FP32, inference mode, no model downloads. Vision runs four residual 3×3 convolutions at 64 channels and 128×128 pixels. The feed-forward layer projects 512 tokens from 1,536 to 4,096 channels and back with GELU. Attention uses 1,024 tokens and eight 64-dimensional heads.
- Inputs originate on CPU. MetalPort moves them with `.cuda()` and uses its FlashAttention adapter for attention. Input transfers and session setup happen before timing. Each path gets five warmups, then 21 synchronized calls. The table shows median milliseconds. JSON adds the 90th percentile, every sample and the final output’s relative L2 error against CPU. A wrong device, shape or dtype, nonfinite error or error above 0.001 fails the test.
- The CLI disables automatic MPS fallback and requests FP32 without TF32 on CUDA. Compare the same suite, route, PyTorch version and runtime hash where possible. Differences of a few percent may be noise. These small tests measure operation latency. Use the video recipe to measure whole-video speed.

### Reproduce the official reports

The full 2.9.1 run requires the [FastWan setup](#fastwan-on-apple-silicon). Run the second command in a 2.14.0 or 2.15.0 environment with the optional MLX extra installed. The six synthetic tests use identical inputs on their native and MetalPort paths.

```sh
python -m metalport benchmark --validate-hardware --fastwan --output m5-full.json
python -m metalport benchmark --validate-hardware --output m5-quick.json
```

Run `python benchmarks/community/compare.py` with either JSON file to compare individual timings. The CLI rejects reports from a different PyTorch build or runtime hash if no matching reference is available.

## Experimental dense attention

After verifying your GPU with `--validate-hardware`, you can run `METALPORT_TILED_ATTENTION=1 metalport benchmark --output tiled.json` to try tiled FP32 dense attention. Compare its dense row with your own default report. The override uses a different floating-point reduction order and can change outputs. The [full script](../../validation/round127/README.md) compares the routes on identical inputs. Unset the variable for official comparisons.

## Cached attention on Apple silicon

```sh
python -m metalport benchmark --decode --output decode.json
python benchmarks/community/compare.py decode.json
```

This adds three download-free FP16 grouped-query attention cases. The labels give the number of queries × cached tokens, query heads / KV heads and head width. The native and MetalPort calls use the same boolean mask aligned to the last queries. Every warmup and timed output must pass a relative L2 check against CPU FP64 within 0.001. A failed check stops the report. These are single attention calls. [The model tests](../../validation/round124/README.md) also measure all layers during eight decode steps.

The JSON field `decode[].metalport_backend` identifies the path that ran. The [optimizer](HARDWARE.md#automatic-selection) checks exact equality before timing either candidate for selection. Passing the benchmark tolerance alone cannot switch the backend. For real Qwen3-VL FP16/BF16 inference, [check the version sweep](REPORTS.md#m4-pro-native-decode-by-pytorch-version) and use PyTorch 2.11 or newer on native MPS.

## FastWan on Apple silicon

Complete the [FastWan installation and weights setup](../../RUNNERS.md#fastwan-video-generation) first. From that checkout and environment, run the following command.

```sh
python -m metalport benchmark --fastwan --output video.json
python benchmarks/community/compare.py video.json
```

This adds one fresh 832×480 render, 81 frames at 16 fps, seed 108, the fixed sailboat prompt, three denoising steps, full FP16 MLX attention and the lightweight TAEHV decoder. Each run keeps a video and a detailed local log in `outputs/` and three latents in `.cache/ports/community-*/`. Share just `video.md` and `video.json`. The latter includes a prompt hash and video checksum. Hardware and encoder versions can change output bytes.

The [current M5 sample](../../evidence/community/selection/m5.json) took **94.94 seconds** in total, including **71.57 seconds** for denoising. The video timer starts after imports. It includes text encoding without prompt reuse, model loading, all three steps, checkpoint writes, decoding and video export. Verification and the synthetic suite are separate. Compare denoising time to isolate GPU-heavy work from startup and disk effects. Check the MLX version and fused rotary flag too. The fused path has a [device-specific validation gate](../../metalport/mlx_rotary.py). An M5 Max may take a different path than this M5.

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

## Reproduce the README highlights

These two optional tests use the original model harnesses and their own M5 reference measurements. Run them from a full Git clone in a fresh virtual environment with Python 3.11 or newer. Use the pinned versions below. The harnesses write to fixed paths in `outputs/`, so save any previous reports elsewhere before repeating a run. Use a regular Python interpreter with assertions enabled.

### Qwen2.5 and Qwen3

For the README results, follow the [fresh and warm FP32 instructions](../../validation/round132/README.md) with `qwen` and `qwen3`. Compare `native_warm` and `optimized_warm` medians in [Qwen2.5](../../evidence/round132/qwen.json) and [Qwen3](../../evidence/round132/qwen3.json). The [v0.28 test](../../validation/round129/README.md) compares packing on and off. The [v0.27 test](../../validation/round128/README.md) measures cache reservation alone.

#### Earlier 1,024-token benchmark

**M5 Max with PyTorch 2.9.1** · [Issue #2](https://github.com/Reasonic/MetalPort/issues/2) reports that native MPS attention let a future token change an earlier output with implicit FP16 and BF16 causality. All decode paths share that prompt cache, including the CPU attention reference. They can agree with each other and still produce the wrong tokens. The reporter saw passing results with PyTorch 2.15.0. The earliest working version is unknown. This recipe uses BF16, while the current README measures FP32.

The reporter [confirmed the prefill fix](REPORTS.md#m5-max-causal-prefill). [Issue #6](REPORTS.md#m4-pro-timings-and-bf16-decode) shows a separate failure in single-query decoding. **A passing prefill test does not validate decode.** Use the [model check](REPORTS.md#local-reproduction-on-m5) for Qwen3-VL.

Run the [native check](causal_check.py) on the benchmark Mac in the same PyTorch environment. It needs no weights or MetalPort installation.

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 python benchmarks/community/causal_check.py
```

All 12 cases should pass. Changing only the second value must leave the first output at zero. The second output should become 0.5. The model test automatically checks its selected BF16 path at 128 and 1,024 tokens before loading weights. If it fails, discard that run and any stale output file. Try the explicit prefill instructions below or retest with another PyTorch version.

The [Qwen test](../../validation/round117/generate.py) downloads no weights itself. The fetch step below needs about 1 GB for the pinned checkpoint. A full clone supplies the fixed input text from commit `ca5d8cd`.

```sh
set -e
python -m pip install 'torch==2.15.0' 'transformers==4.57.3' 'tokenizers==0.22.1' 'numpy==2.2.6' .
python fetch_ports.py qwen
mkdir -p outputs/round117
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 python validation/round117/generate.py source
python benchmarks/community/compare.py --qwen outputs/round117/qwen-source.json
```

The earlier [M5 reference](../../evidence/round117/results.json) predates the single-query audit. Treat those timings as historical. The harness now checks 192 real attention calls on each native path in separate untimed replays against CPU FP64. A failing masked baseline blocks the report. The unmasked path is diagnostic and always excluded from the comparison. On our M5 with PyTorch 2.9.1 the masked BF16 audit failed 7 of 192 checks with either prefill choice. PyTorch 2.15.0 passed the same audit.

The commands above use the build that passed here. For diagnostics, `--fp32-decode` promotes only the native masked attention operation to FP32. It keeps the model and cache in BF16, checks the result after casting back and writes `qwen-source-fp32-decode.json`. This is a local diagnostic with different attention precision. The comparator suppresses reference speedups. Discard a failing result even when all eight IDs agree. In an explicit-prefill run on 2.9.1, the upcast alone still failed. [See the two prefill modes](../../evidence/community/issues/qwen25-decode.json).

**Explicit prefill workaround** · With the same dependencies and weights, use this if implicit BF16 fails and the explicit BF16 checks pass. Only the prompt uses an explicit lower-triangular mask. The decode paths and reference token checks stay the same.

```sh
set -e
mkdir -p outputs/round117
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 python validation/round117/generate.py source --explicit-prefill
python benchmarks/community/compare.py --qwen outputs/round117/qwen-source-explicit.json
```

The comparator shows local medians only for explicit prefill, upcast decode or a different PyTorch version. It still rejects mismatched tokens, numerical errors and unstable results on the compared paths. Legacy reports lack native check data, so rerun them before sharing.

### HunyuanVideo 1.5

This is a denoising test. The [M5 reference](../../evidence/round89/results.json) used 32 GB of memory and took **249.64 s** with stock Diffusers unpacking and **106.24 s** with MetalPort dynamic placement. Allow about 20 GB for the packed transformer and text weights, plus at least 12 GB of free space while running. Review the model terms before downloading.

```sh
set -e
python -m pip install 'torch==2.9.1' 'torchvision==0.24.1' 'transformers==4.57.3' 'diffusers==0.37.1' 'gguf==0.19.0' 'numpy==2.2.6' 'accelerate==1.11.0' 'sentencepiece==0.2.1' pillow .
mkdir -p .cache/round83 .cache/round88 outputs/round89
curl -fsSL 'https://huggingface.co/api/models/hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v/revision/286be7ce72277246578a3e3cc2487e95ddae5bcf?blobs=true' -o .cache/round83/full.json
curl -fLsS --retry 2 --max-filesize 5090407648 --continue-at - -o .cache/round88/transformer.gguf https://huggingface.co/jayn7/HunyuanVideo-1.5_T2V_480p-GGUF/resolve/6aac325460d2f2cfe49ad8fb71f5ed2e4f1c5e24/480p/hunyuanvideo1.5_480p_t2v-Q4_K_M.gguf
python validation/round89/fetch.py config text
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
python validation/round89/encode.py
python validation/round89/video.py dynamic 224x384x17x20 89
python validation/round89/video.py native 224x384x17x20 89
python benchmarks/community/compare.py --hunyuan outputs/round89
```

Each run makes 40 predictions across 20 guided steps for 17 frames at 384 × 224. The comparison checks the prompt, model and schedule, then requires the two local paths to agree on every prediction hash and the final latent hash. The [full pipeline guide](../../validation/round89/README.md) covers optional decoding and video export.
