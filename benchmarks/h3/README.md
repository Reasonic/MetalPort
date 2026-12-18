# MiniMax H3 on Apple silicon

[MetalPort H3](../../metalport/h3.py) generates a video and a stereo soundtrack from one prompt. This specialized runner reads the [MLX-Serve FL2VA 4-bit pack](https://huggingface.co/ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit) directly. It has its own denoising loop and does not start MLX-Serve. The optional comparison runs the published MLX-Serve binary separately.

Powered by MiniMax H3. Review the [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) before downloading or running the model. It excludes the US, UK, EU and South Korea. The weights and Turbo adapter have separate terms from MetalPort. This repository does not ship either.

## Apple M5 results

**355.00 seconds for 124 frames at 864×480 with stereo audio** on the 32 GiB M5. The median of four paired runs improved by 15.42 seconds (4.2%). Every pair produced identical RGB, stereo PCM and MP4 files. This is a renderer measurement, including loading and decoding but excluding MP4 packaging.

### Repeated comparisons

Each pair used fresh processes on the same Mac. The starting version alternated between pairs. The control was [398527b](https://github.com/Reasonic/MetalPort/commit/398527bc8a040296a249e344e7ca3d6206a81a4f). The new version changes how dense attention is scheduled and combines adapter projections with the operations that consume them. Both versions use the same pack, four steps and full attention.

| Scene | Frames | Pairs | Control median | Updated median | Time saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sailboat 864×480 | 124 | 4 | 370.42 s | 355.00 s | 4.2% |
| Train 704×384 | 124 | 2 | 214.18 s | 205.38 s | 4.1% |
| Kites 832×480 | 107 | 1 | 283.05 s | 270.78 s | 4.3% |
| Kingfisher 480×256 | 56 | 2 | 41.11 s | 40.09 s | 2.5% |

[All nine pairs, prompts, seeds and SHA-256 hashes](m5-fusion.json) cover four distinct requests. The full-size results ranged from 353.98 to 356.06 seconds on the new build. Peak MLX allocation fell from 15.37 to 15.02 GiB. Small samples limit the precision of these estimates. These checks do not establish equivalence on other prompts, hardware or weights.

### Optional block queue

Add `--queue-blocks` to the MetalPort command to submit up to four dependent transformer blocks before waiting on the CPU. Two additional 864×480 runs took **349.67 s and 348.16 s** with the same peak allocation and identical media. This option has fewer measurements and remains off by default. One run with the updated attention schedule but with `--separate-adapters` took 359.21 s. These additional trials are excluded from the paired medians.

### Previous single runs

The 32 GiB M5 rendered 124 frames at 864×480 with stereo audio in **376.04 seconds**. Tiled attention and a new decoder weight layout saved **7.56 seconds (2.0%)** over the previous version. Total time fell **23.8%** from the original. The RGB frames, PCM samples and MP4 were byte-identical across all five versions. Each ran once with the same prompt and seed on macOS 26.6.2. Timings can vary.

| Stage at 864×480 | Original | [First pass](m5-optimized.json) | [Head batching](m5-transfer.json) | [4-bit schedule](m5-q4.json) | [Tiled attention and decoder](m5-dense.json) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text | 3.33 s | 2.61 s | 2.54 s | 2.56 s | 2.57 s |
| Transformer setup and four steps | 389.61 s | 344.71 s | 322.20 s | 296.41 s | 290.49 s |
| Video decoder | 97.88 s | 85.12 s | 82.21 s | 82.18 s | 80.50 s |
| Audio decoder | 2.57 s | 2.46 s | 2.43 s | 2.45 s | 2.48 s |
| **Pipeline total** | **493.39 s** | **434.89 s** | **409.38 s** | **383.60 s** | **376.04 s** |
| Peak MLX allocation | 15.37 GiB | 14.96 GiB | 15.16 GiB | 15.16 GiB | 15.37 GiB |

All **800 large 4-bit projections** and **200 joint attention evaluations** used the optimized paths. Every query still attends to every real key. The tiled version used an extra 0.21 GiB of peak MLX memory versus the previous run.

A second prompt showed a kingfisher at 480×256 with 56 frames and seed 314. It took **41.67 s** versus 41.64 s previously, with identical video and audio. At 2,257 tokens it used the new decoder layout and kept the earlier short-sequence attention. The 0.03 s difference is too small to draw a speed conclusion.

Automatic optimization requires the tested M5, macOS 26.6.2 and MLX 0.32.5 combination plus successful numerical probes. See [how to test the new paths separately](#isolate-attention-and-video-decoding).

### Comparison with MLX-Serve

Each run generated 124 frames in 5.17 seconds of footage with audio. MLX-Serve ran first, followed by the original MetalPort run. The first optimized version took **10.5% less time** than the earlier MLX-Serve run. Each configuration ran once. See the [original timings and hashes](m5.json) and [optimization results](m5-optimized.json).

| Stage at 704×384 | MetalPort original | First optimization | MLX-Serve |
| --- | ---: | ---: | ---: |
| Tokenization and text encoding | 2.65 s | 2.56 s | 4.11 s |
| Transformer setup, refinement and sampling | 213.76 s | 194.06 s | 212.73 s |
| ↳ Four denoising steps within sampling | 211.94 s | 192.49 s | 208.23 s |
| Video decoding | 52.80 s | 45.76 s | 53.82 s |
| Audio decoding | 2.57 s | 2.43 s | 2.93 s |
| **Pipeline total** | **271.78 s** | **244.81 s** | **273.59 s** |

The pair used 43 text tokens, 10,225 packed rows and 200 joint attention calls. MetalPort used MLX 0.32.5 with a 768 MiB cache limit. MLX-Serve 26.12.4 shipped MLX 0.33.0 and reported a 2,048 MB buffer pool cap. The frames showed the same boat, lake and motion with differences in detail. RGB PSNR between runs was 25.18 dB. The audio differed by 1.20% of full scale RMS over the first 165,333 samples per channel. MLX-Serve included 267 additional samples per channel.

At **864×480**, MLX-Serve's memory check required about 18.7 GiB and reported 14.3–17.3 GiB available on the first two attempts. The largest smaller canvas admitted in the tested sequence was 704×384. The memory check depends on other activity on the Mac. Its estimate and the MetalPort allocation counter measure different things.

The two MetalPort renders also matched byte for byte at 704×384. To repeat this comparison, add `--width 704 --height 384 --out outputs/h3/704x384` to both run commands below and use `python benchmarks/h3/compare.py outputs/h3/704x384`. For the original path, use `--no-optimized` and a separate output folder.

## Run it

Use an Apple silicon Mac, FFmpeg on PATH, Python 3.13 and a fresh environment at the MetalPort repository root. Allow at least 45 GB for the pack and outputs, plus space for the environment and macOS swap. Other applications can significantly reduce available unified memory.

```sh
python3.13 -m venv .venv-h3
source .venv-h3/bin/activate
python -m pip install -e '.[mlx]' 'tokenizers==0.23.3' \
  'mlx-gen @ git+https://github.com/lpalbou/mlx-gen.git@27237305563455f32439b2d4818a0529c2fd794b'
python benchmarks/h3/prepare.py --download
python benchmarks/h3/run.py metalport
```

The first command with `--download` fetches 41.1 GB. Rerun without that flag to verify the local pack against [the pinned hashes](pack.json). All three scripts accept local paths. Use `--model DIR` with preparation and generation, and pass the output directory as the comparison script's positional argument.

The default output is `outputs/h3/metalport.mp4`. The same folder contains timings, raw RGB frames and interleaved stereo PCM16. Use a new `--out` directory for each pair. For example, add `--width 512 --height 288 --frames 39 --seed 42 --out outputs/h3-small` to both generation commands. Dimensions must be multiples of 32. The port accepts 22–345 frames on the 17n+5 ladder, subject to a 32,767 packed-token limit. Small canvases and short clips are useful for testing and can hurt visual quality.

## Compare with MLX-Serve

Download the Apple silicon CLI archive from [MLX-Serve v26.12.4](https://github.com/ddalcu/mlx-serve/releases/tag/v26.12.4), verify the published SHA-256 and extract it with its bundled libraries. Run one backend at a time. Include the MetalPort run above.

```sh
python benchmarks/h3/run.py mlx-serve --binary /path/to/mlx-serve
python benchmarks/h3/compare.py outputs/h3
```

The comparison starts a loopback-only server on an ephemeral port, submits one request and shuts it down. Both paths use the same prompt, seed, resolution, frame count, 4-bit group-64 weights, included Turbo adapter, four full evaluations, shifts 12 and 3, 24 fps and 32 kHz stereo. Optional attention and step reuse are off. Input text goes straight to the tokenizer.

Compare the sum of the four denoising steps and the sum of the internal pipeline stages. The latter includes loading weights, text encoding, sampling and both decoders. MP4 encoding, server startup and HTTP transport are outside that comparison. The standalone request timer includes transport for MLX-Serve. Peak RSS is the process high-water mark on macOS. MLX's peak allocation counter measures a different quantity.

The script checks both requests and media hashes, reports RGB PSNR and compares overlapping PCM samples. It reports the two sample counts separately because whole latent hops and the video cutoff can differ. These metrics describe agreement for one seed. They cannot establish overall model quality. An allocation refusal has no throughput and cannot establish a speedup.

## Reproduce the MetalPort optimization tests

Run each command separately with the same pack and free memory. The comparison checks the prompt, seed, request settings, MLX version, device, token count and full attention count. It reads the raw media and verifies the recorded SHA-256 hashes.

```sh
python benchmarks/h3/run.py metalport --no-optimized --out outputs/h3-original
python benchmarks/h3/run.py metalport --optimized --out outputs/h3-optimized
python benchmarks/h3/compare.py outputs/h3-optimized --original outputs/h3-original
```

For two optimized revisions, keep the previous run's raw files and JSON together and pass that directory with `--previous`. The comparison checks both sets of hashes before reporting speed and output differences.

```sh
python benchmarks/h3/compare.py outputs/h3-new --previous outputs/h3-optimized
```

### Isolate adapter fusion

The new kernels compute the last low-rank projection inside QKV preparation, gated residual addition or SwiGLU. A separate kernel combines RMS normalization and modulation. They keep the original BF16 rounding points and avoid writing large intermediate arrays. The helpers check shapes, MLX and hardware versions and run a numerical probe before dispatch. Unsupported inputs retain the separate operations.

To turn off all four fusions while keeping the new attention schedule, use the following commands. For the entire previous version including the previous attention schedule, run the control commit separately.

```sh
python benchmarks/h3/run.py metalport --separate-adapters --out outputs/h3-separate
python benchmarks/h3/run.py metalport --out outputs/h3-fused
python benchmarks/h3/compare.py outputs/h3-fused --previous outputs/h3-separate
python benchmarks/h3/fusion.py --h3 .cache/h3/serve --repeats 10 \
  --qwen .cache/ports/qwen/model.safetensors .cache/ports/qwen3/model.safetensors
```

The last command checks each output bit before timing. The optional Qwen test uses the first 4,096 embedding rows and first-layer gate and up projections with synthetic rank-64 and rank-128 adapters. It measures the final adapter projection and activation only. Those operations took 1.31–1.50 ms versus 2.65–3.02 ms for Qwen2.5 and 0.88–1.02 ms versus 1.75–1.99 ms for Qwen3. This does not measure language generation.

| H3 block zero at 15,442 rows | Separate median | Fused median |
| --- | ---: | ---: |
| RMS normalization and modulation | 5.25 ms | 2.81 ms |
| Adapter and residual | 9.25 ms | 4.31 ms |
| Adapter and QKV preparation | 27.31 ms | 20.89 ms |
| Adapter and SwiGLU | 42.76 ms | 16.91 ms |

The updated dense attention schedule also passed the [FastWan operator check](dense.py) at 15,442 rows. It took 104.08 ms with explicit padding versus 114.92 ms with head batching, using ten repetitions. This measures one attention operation.

These operator timings use synthetic activations and real weights. The base projection and first low-rank projection are precomputed. Times alternate between separate and fused execution over ten repetitions.

### Isolate attention and video decoding

Both runs below use the optimized 4-bit schedule. The first restores the previous per-head attention dispatch and decoder layout. The second uses the current automatic selection.

```sh
python benchmarks/h3/run.py metalport --previous-dense --out outputs/h3-before-dense
python benchmarks/h3/run.py metalport --out outputs/h3-dense
python benchmarks/h3/compare.py outputs/h3-dense --previous outputs/h3-before-dense
```

At the default size, check for `tiled_attention_calls` of 200 and `input_major_decoder` set to true in the new run's JSON. The [Metal kernel](../../metalport/mlx_dense.metal) processes all heads in one dispatch. Each workgroup handles 64 queries for one head and visits every key in blocks of 32. [QKV preparation](../../metalport/mlx_packed.py) fills the last tile with zeros. The kernel excludes the extra keys from the softmax and drops the extra queries. It uses safe math because fast math changed some BF16 values in our tests.

The new attention path requires the tested M5 stack, a successful numerical probe, 128 channels per head and at least 10,000 tokens. The decoder stores the FP16 feed-forward output weights in input-by-output order once and reuses them across video tiles. It keeps the prior layout if either image dimension is below 256 pixels.

To isolate the attention and decoder timings, run the [operator benchmark](dense.py). The optional FastWan check includes the cost of explicit padding. It uses the same input projections on both paths. The decoder test times a single tile with both weight layouts prepared. The full render includes the layout change.

```sh
python benchmarks/h3/dense.py --h3 .cache/h3/serve --repeats 6 \
  --wan .cache/ports/fastwan/diffusion_pytorch_model.safetensors
```

### Isolate the 4-bit projections

Use these commands on the tested M5 stack to change only the 4-bit matrix multiplication schedule. Both runs keep the other attention, adapter and decoder optimizations.

```sh
python benchmarks/h3/run.py metalport --previous-dense --stock-q4 --out outputs/h3-stock-q4
python benchmarks/h3/run.py metalport --previous-dense --out outputs/h3-q4
python benchmarks/h3/compare.py outputs/h3-q4 --previous outputs/h3-stock-q4
```

Check `q4_row_calls` in each run's `metalport.json`. Expect zero for stock MLX and 800 for the new schedule at the default resolution. Those 800 calls cover four projections per transformer block, 50 blocks and four steps. Both RGB and PCM comparisons should report `true`.

[The Metal kernel](../../metalport/mlx_q4.py) uses MLX's installed staged NAX matrix multiplication code. Adjacent workgroups advance through 64-row tiles of the input while using the same output columns. This lets them reuse a panel of packed weights. Every dot product still accumulates in the original order, including the partial last tile. No weight expansion is stored between calls.

The schedule is for inference with affine 4-bit weights in groups of 64, BF16 inputs, scales and biases, and a shared 2D weight matrix. It requires 2,048–32,767 rows, an input width of 4,096–32,768 and an output width of 1,024–32,768, both divisible by 64. The H3 runner uses ordinary MLX for other shapes. The NAX headers are private to MLX, so the optimization also requires the tested software and hardware combination and an exact numerical probe. Missing headers or a failed probe leave stock MLX active.

To measure just the multiplications, use the [projection benchmark](q4.py). It warms up both paths, compares the output bits, then alternates their order. It stops if the optimized path is unavailable. The FastWan input is optional.

```sh
python benchmarks/h3/q4.py --h3 .cache/h3/serve --repeats 6 \
  --wan .cache/ports/fastwan/diffusion_pytorch_model.safetensors
```

### Other operator benchmarks

The operator benchmark uses synthetic activations and real 4-bit projection weights. It times each primitive after warmup with a synchronization at every repetition. To test another block or sequence length, change `--block` or `--rows`.

```sh
python benchmarks/h3/operators.py --rows 15442 --block 0 --repeats 3
python benchmarks/h3/operators.py --rows 15442 --block 21 --repeats 5
python benchmarks/h3/ablate.py --out outputs/h3/experiments
```

### Where the time goes

In the [first operator tests](m5-optimized.json), MLX reported the M5 neural accelerators available. With the stock MLX schedule the four large projections took 0.94 s in block 0 and 0.92 s in block 21 when measured separately and summed by median. Expanding the weights to BF16 for each multiply took 1.18 s and 1.17 s respectively. The smaller attention output projection sometimes benefited from expansion, but the other projections dominated. We kept the packed 4-bit path.

The normalization, rotation and attention benchmark went from 690 to 691 ms in block 0 and 683 to 641 ms in block 21. Both outputs matched exactly. These isolated measurements vary and do not explain the entire pipeline speedup. Multiplying the earlier stock projection medians by 200 block evaluations gives roughly 183–188 s. The 4-bit scheduling tests below measure the updated path.

### 4-bit projection results

The [six alternating measurements](m5-q4.json) used real first-block weights with synthetic BF16 activations. Each operation matched stock MLX bit for bit. Times are medians after warmup and include synchronization. The H3 transformer and Qwen3-VL text encoder use the 4-bit weights from the same pack. FastWan's feed-forward weight was quantized once for this test. Both paths used the resulting matrix. FastWan's default renderer is unchanged.

| Projection | Rows | Stock MLX | MetalPort | Time saved |
| --- | ---: | ---: | ---: | ---: |
| H3 QKV | 15,442 | 247.64 ms | 223.63 ms | 9.7% |
| H3 attention output | 15,442 | 90.72 ms | 76.69 ms | 15.5% |
| H3 feed-forward input | 15,442 | 329.24 ms | 305.57 ms | 7.2% |
| H3 feed-forward output | 15,442 | 249.00 ms | 153.06 ms | 38.5% |
| Qwen3-VL attention output | 4,096 | 23.12 ms | 21.68 ms | 6.2% |
| Qwen3-VL feed-forward input | 4,096 | 71.85 ms | 68.39 ms | 4.8% |
| Qwen3-VL feed-forward output | 4,096 | 131.06 ms | 69.95 ms | 46.6% |
| FastWan feed-forward output | 4,096 | 8.51 ms | 7.26 ms | 14.6% |

Extrapolating the four H3 projection medians across 200 block evaluations gives 183.32 s for stock MLX and 151.79 s with the new schedule. This estimate excludes attention, adapter updates, activation functions, encoding and decoding. The 4-bit change saved 25.77 s in the full render before the subsequent attention and decoder optimizations.

### Tiled attention and decoder results

The [six alternating trials](m5-dense.json) used the earlier per-head attention path as the baseline. All three output tensors matched bit for bit. The decoder measurement includes all transformer blocks for one tile. The FastWan result measures self-attention with real first-block projection weights and synthetic inputs. The FastWan renderer remains unchanged.

| Operation | Previous median | New median | Time saved |
| --- | ---: | ---: | ---: |
| H3 BF16 adapter, QKV preparation and attention, 15,442 tokens | 558.00 ms | 534.44 ms | 4.2% |
| H3 FP16 decoder, one 7×16×16 latent tile | 767.21 ms | 751.87 ms | 2.0% |
| FastWan FP16 attention with explicit padding, 15,442 tokens | 116.42 ms | 114.07 ms | 2.0% |

### Cross-model results

These are medians of eight alternating runs after warmup on the same M5. All eight operator comparisons produced identical output bits. The results measure just the listed operations. Only H3 was timed end to end in this round.

| Operation | Baseline | Optimized |
| --- | ---: | ---: |
| H3 dense attention | 613.63 ms | 539.75 ms |
| H3 adapter, QKV preparation and dense attention | 646.84 ms | 574.50 ms |
| H3 adapter and SwiGLU | 46.06 ms | 24.51 ms |
| FastWan 2.1 1.3B dense attention | 129.29 ms | 117.66 ms |
| Qwen2.5 0.5B SwiGLU | 1.72 ms | 1.12 ms |
| Qwen2.5 0.5B with test adapter | 3.56 ms | 1.85 ms |
| Qwen3 0.6B SwiGLU | 1.17 ms | 0.81 ms |
| Qwen3 0.6B with test adapter | 2.34 ms | 1.27 ms |

The first two H3 rows overlap. The second includes the attention work in the first. [Raw timing samples](m5-transfer.json) list Qwen2.5 first and Qwen3 second.

### Reproduce the cross-model tests

[transfer.py](transfer.py) takes local checkpoints. Each model flag is optional. It warms up both paths, verifies finite and bit-identical outputs, then alternates timing order. The timer includes synchronization. The script exits on a mismatch.

```sh
python benchmarks/h3/transfer.py --repeats 8 \
  --h3 .cache/h3/serve \
  --wan .cache/ports/fastwan/diffusion_pytorch_model.safetensors \
  --qwen .cache/ports/qwen/model.safetensors .cache/ports/qwen3/model.safetensors
```

H3 and FastWan use first-block weights, synthetic inputs and rotary angles with 15,442 tokens. The timed attention includes reshaping for the output projection. H3 also tests the Turbo adapter addition with QKV preparation and the feed-forward activation. FastWan already uses head batching for long renders, so this measures the difference from a single attention dispatch.

The Qwen tests use the first 4,096 embedding rows and real normalization and feed-forward weights. They measure the activation on its own and with synthetic rank-64 adapter updates. Projections are outside the timer. These checks cover individual operations. A language model's causal attention and grouped queries are outside the scope of the unmasked video attention path.

### What would it take to reach two minutes?

The measured 355.00 s median needs another **2.96×** speedup to finish in 120 seconds. Median sampling alone took 269.57 s and video decoding took 80.43 s.

At 15,442 tokens, the four main projections account for about 2.38 quadrillion arithmetic operations over 200 blocks. The two dense attention products add another 1.37 quadrillion. This counts a multiply and an addition separately, using `2 × rows × input width × output width` per projection and `4 × rows² × 56 × 128` for attention per block. The weights stay packed at four bits.

Even allowing all 120 seconds for just those products would require an average of **31.2 trillion operations per second**. The remaining work includes unpacking, adapter updates, softmax, text encoding and decoding video and audio. This estimate describes the current algorithm and leaves room for different implementations.

### Testing shortcuts

[ablate.py](ablate.py) compares original and optimized sampling on a separate 480×256, 56-frame prompt. It also tries three changes independently. Each run shares the prompt encoding and uses the same initial noise. The narrow-overlap trial repeats just the decoder on the optimized latents. Sparse attention keeps all text and audio keys, the local half of the video and every fourth frame of the distant half. The reuse test substitutes eight middle blocks' attention outputs from step two during step three. These shortcuts are confined to the experiment. The report records pre-encode RGB and float waveform errors, timings and call counts.

### Earlier experiments on the second prompt

| Kingfisher clip, seed 314 | Sampling | Video decode | Difference from original |
| --- | ---: | ---: | --- |
| Original | 38.06 s | 8.31 s | Reference |
| Optimized | 37.55 s | 7.51 s | Identical RGB and float audio |
| 32-pixel tile overlap | Reused optimized latents | 4.99 s | 39.81 dB RGB PSNR, audio identical |
| Sparse attention | 36.94 s | 7.48 s | 14.40 dB RGB PSNR, different audio |
| Attention reuse | 36.74 s | 7.47 s | 16.64 dB RGB PSNR, different audio |

These single-run timings exclude text encoding and audio decoding. On this prompt, the sparse and reuse variants each saved less than one second of sampling and changed the composition. Narrower tile overlap preserved the scene more closely but changed individual color values by up to 126 levels out of 255. PSNR measures pixel agreement with the original render. It cannot determine which version looks better.

## What runs where

- [MLX-Gen](https://github.com/lpalbou/mlx-gen/tree/27237305563455f32439b2d4818a0529c2fd794b/src/mflux/models/minimax_h3) provides Qwen3-VL layers, geometry helpers and VAE definitions. MetalPort maps the pack's parameter layouts, including the decoder's per-head QKV order, and releases text layers after use.
- MetalPort runs the 50 joint transformer blocks with packed affine 4-bit projections, additive Turbo LoRA, reusable modulation tables and independent audio and video clocks. The two text refinement blocks run once. [Metal kernels](../../metalport/mlx_packed.py) handle partial split-half RoPE, indexed modulation and gated residuals. [Dense attention](../../metalport/mlx_ops.py) uses MLX fused SDPA on all packed tokens.
- Video decode uses FP16 weights and audio decode uses FP32. MLX-Serve uses its own BF16 decoder path. Different kernels, arithmetic and library versions can change output at a fixed seed. This is an implementation comparison, not a claim of identical math.
- This version covers text-to-audio-video with the pinned FL2VA pack. Image conditioning, reference inputs, other packs, custom adapters and training are outside the tested path.
