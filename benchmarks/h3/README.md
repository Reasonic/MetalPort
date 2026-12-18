# MiniMax H3 on Apple silicon

[MetalPort H3](../../metalport/h3.py) generates a video and a stereo soundtrack from one prompt. This specialized runner reads the [MLX-Serve FL2VA 4-bit pack](https://huggingface.co/ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit) directly. It has its own denoising loop and does not start MLX-Serve. The optional comparison runs the published MLX-Serve binary separately.

Powered by MiniMax H3. Review the [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) before downloading or running the model. It excludes the US, UK, EU and South Korea. The weights and Turbo adapter have separate terms from MetalPort. This repository does not ship either.

## Apple M5 results

On a 32 GiB M5 running macOS 26.6.2, the optimized renderer saved **58.50 seconds** on a 124-frame, 864×480 render with stereo audio. The RGB frames, PCM samples and MP4 matched byte for byte. These are single runs with the same input and seed, so elapsed times can vary.

| Stage at 864×480 | Original | Optimized |
| --- | ---: | ---: |
| Text | 3.33 s | 2.61 s |
| Transformer setup and four steps | 389.61 s | 344.71 s |
| Video decoder | 97.88 s | 85.12 s |
| Audio decoder | 2.57 s | 2.46 s |
| **Pipeline total** | **493.39 s** | **434.89 s** |
| Peak MLX allocation | 15.37 GiB | 14.96 GiB |

The optimized path runs all 200 joint attention calls. One Metal kernel normalizes each query and key, applies split-half rotation and writes head-major Q/K/V for fused SDPA. The large feed-forward layers use a compiled SwiGLU expression. The video decoder combines normalization, rotation and layout conversion while preserving the original FP32 sum order and FP16 rounding. Automatic selection requires the tested M5, macOS 26.6.2 and MLX 0.32.5 combination plus a successful numerical probe. Other machines can opt in with `--optimized`.

### Comparison with MLX-Serve

Each run generated 124 frames in 5.17 seconds of footage with audio. MLX-Serve ran first, followed by the original MetalPort run. A subsequent optimized run took **10.5% less time** than the earlier MLX-Serve run. Each configuration ran once. See the [original timings and hashes](m5.json) and [optimization results](m5-optimized.json).

| Stage at 704×384 | MetalPort original | MetalPort optimized | MLX-Serve |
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

The operator benchmark uses synthetic activations and real 4-bit projection weights. It times each primitive after warmup with a synchronization at every repetition. To test another block or sequence length, change `--block` or `--rows`.

```sh
python benchmarks/h3/operators.py --rows 15442 --block 0 --repeats 3
python benchmarks/h3/operators.py --rows 15442 --block 21 --repeats 5
python benchmarks/h3/ablate.py --out outputs/h3/experiments
```

### Where the time goes

MLX reported the M5 neural accelerators available. The four large projections took 0.94 s in block 0 and 0.92 s in block 21 when measured separately and summed by median. Expanding the weights to BF16 for each multiply took 1.18 s and 1.17 s respectively. The smaller attention output projection sometimes benefited from expansion, but the other projections dominated. We kept the packed 4-bit path.

The normalization, rotation and attention benchmark went from 690 to 691 ms in block 0 and 683 to 641 ms in block 21. Both outputs matched exactly. These isolated measurements vary and do not explain the entire pipeline speedup. With 200 block evaluations, even the packed projection measurements alone extrapolate to roughly 183–188 s. Reaching 120 s at this resolution would require substantially faster projections or fewer computations. This extrapolation is a diagnostic, not a hardware limit.

### Testing shortcuts

The second script compares original and optimized sampling on a separate 480×256, 56-frame prompt. It also tries three changes independently. Each run shares the prompt encoding and uses the same initial noise. The narrow-overlap trial repeats just the decoder on the optimized latents. Sparse attention keeps all text and audio keys, the local half of the video and every fourth frame of the distant half. The reuse test substitutes eight middle blocks' attention outputs from step two during step three. These shortcuts are confined to the experiment. The report records pre-encode RGB and float waveform errors, timings and call counts.

### What changed on the second prompt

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
