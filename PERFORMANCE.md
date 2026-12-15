# MetalPort performance on Apple M5

[Automatic runner](#automatic-runner) · [Compare alternatives](#comparison-with-other-projects) · [Language, vision and speech](#language-vision-and-speech) · [Mamba](#mamba) · [FastWan](#fastwan) · [Upscaling and 3D](#upscaling-and-3d) · [Reproduction](#reproduction)

These measurements come from a MacBook Pro with an Apple M5, a 10-core GPU and 32 GB of unified memory. The PyTorch tests used 2.9.1. FastWan used MLX 0.32.5. The report separates two questions.

- **How much does CUDA compatibility cost?** The v0.13 CPU benchmark compares the same pretrained model with and without MetalPort. Source placement brought the one-token median overhead down to 0.2%. Its effect was small on longer inputs.
- **How fast can a tuned Mac implementation run?** Earlier GPU experiments used [specialized runners](RUNNERS.md). They change kernels, precision, layout or the amount of work. Their gains apply to those implementations and inputs.

On MPS, both placement modes passed all six unchanged demos. HED ran within 0.2% of native PyTorch across the five median timings. The specialized FastWan runner took 26.5% less time than FastMetal-QAD on the tested prompt, with visibly different output. The measurements below cannot separate the cost of CUDA from differences in GPU hardware or establish a ranking against NVIDIA GPUs.

## Automatic runner

### Placement overhead

The [placement benchmark](benchmark_placement.py) uses pretrained nanoGPT, batch size one, FP32 and one CPU thread. The native path requests CPU directly. The other paths request CUDA and redirect to the same CPU. The v0.12 column uses the previous wheel's placement implementation inside the current benchmark harness. All paths shared weights and returned exactly equal logits.

**Median milliseconds per forward pass** across 96 timed groups per cell. Lower is better.

| Input tokens | Native PyTorch | v0.12 dynamic | v0.13 dynamic | v0.13 source |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.808 | 0.958 | 0.927 | 0.804 |
| 128 | 8.473 | 8.728 | 8.742 | 8.401 |
| 256 | 15.857 | 16.356 | 16.489 | 15.994 |

**Median overhead relative to native** pairs each measurement with its native control in the same round. Computing the ratio before taking the median explains why the signs can differ from a comparison of the pooled medians above.

| Input tokens | v0.12 dynamic | v0.13 dynamic | v0.13 source |
| ---: | ---: | ---: | ---: |
| 1 | +18.5% | +15.8% | +0.2% |
| 128 | +2.9% | +2.5% | +0.4% |
| 256 | +1.4% | +1.4% | −1.0% |

Three fresh processes each ran 32 rounds after four warmup passes per path. Order rotated and reversed every four rounds. Each group averaged eight, two or one passes for the three lengths, respectively. Timing excluded loading, setup, outer context entry and output comparison. The test used no KV cache. One-token latency says little about sustained generation speed. Another workload was active on the Mac, so treat differences near zero as timing noise.

Dynamic placement covers operations inside dependencies. Source placement limits interception to recognized calls in transformed local Python files. This avoids repeated work on ordinary tensor operations. Keep the dynamic default when device requests originate in installed packages. See [placement options and tuning](SPEED.md), the [summary](evidence/placement/comparison.json) and [run 1](evidence/placement/run-1.json), [run 2](evidence/placement/run-2.json) and [run 3](evidence/placement/run-3.json).

### Compatibility and output quality

Both v0.13 modes reproduced all six v0.12 CPU output hashes, for **12 of 12 matches**. The upstream scripts and weights were unchanged. The first four demos failed on v0.11 at the CuPy import. MetalPort now recognizes those specific implementations and supplies correlation or adaptive separable convolution.

| Pretrained demo | CPU output check |
| --- | --- |
| PWC-Net | Warping reduced mean absolute RGB error from 8.81 to 4.37 |
| LiteFlowNet | Warping reduced mean absolute RGB error from 8.80 to 4.06 |
| UnFlow | Warping reduced mean absolute RGB error from 20.81 to 7.73 |
| SepConv | Grove2 intermediate frame scored 35.54 dB PSNR vs 23.28 dB for frame averaging |
| HED | 480×320 edge map PNG matched v0.11 byte for byte |
| nanoGPT | All 100 sampled characters matched the project's seeded native CPU run |

Flow error compares aligned pixels in the valid region. It measures image alignment on one pair per run. The checks establish regression coverage for pinned examples. Five projects share a maintainer, and the suite has no NVIDIA reference outputs. See [revisions and inputs](REAL_MODELS.md), [v0.12 checks](evidence/real-cpu/results.json) and [v0.13 hashes](evidence/placement/comparison.json).

### M5 checks with the published code

The [v0.12 GPU baseline](evidence/performance/v012-mps.json) passed five demos. Border padding in UnFlow required a [shared sampling route](metalport/warp.py). The rebuilt v0.13 wheel passed all six unchanged demos with [dynamic placement](evidence/dynamic-mps/results.json) and [source placement with tuning](evidence/tuned-mps/results.json). Validation checked actual MPS tensors at layer boundaries, synchronized each project and disabled implicit MPS fallback.

The [CPU and GPU differences](evidence/performance/gpu-accuracy.json) include mean flow endpoint differences below 0.00011 pixels, 35.54 dB interpolation PSNR against the target and two HED pixels differing by one intensity level. Both MPS paths produced the same nanoGPT continuation. The first token logits had 0.0344% relative L2 error against FP32 CPU and agreed on the top token. The sampled CPU continuation differed. See [inputs and interpretation](REAL_MODELS.md).

### Experimental Metal selection

The opt-in `--tune-metal` flag tests eligible kernels for an observed input and shape. It alternates six synchronized timings per candidate and requires at least 1.05× speedup plus numerical agreement. Selection costs time on the first call. The bundled motion candidates cover FP32 correlation and adaptive separable convolution. The optional attention provider requires a newer PyTorch version than this environment provides. The [selection rules](SPEED.md) describe precision limits, cache scope and reference paths. The [direct tests](evidence/kernel-checks.json) recorded first-call cost separately from cached calls. Synthetic calibration plus one result took 36–180 ms per shape, after the direct shader check. The selector retained the reference for a 3×5 filter. SDPA stayed active on PyTorch 2.9.1.

The table reports medians in milliseconds for **operators on real model inputs**, with one warmup and six alternating synchronized trials per path. These are internal calibration measurements. They exclude other layers and do not predict total latency on a single image.

| Model and operation | Input C × H × W or filter | MPS reference | Metal | Ratio |
| --- | --- | ---: | ---: | ---: |
| [PWC-Net correlation](evidence/tuned-mps/pwc.json) | 196 × 7 × 16 | 2.802 | 0.305 | 9.2× |
| PWC-Net correlation | 96 × 28 × 64 | 3.594 | 0.325 | 11.1× |
| PWC-Net correlation | 32 × 112 × 256 | 15.097 | 3.791 | 4.0× |
| [LiteFlowNet correlation](evidence/tuned-mps/liteflownet.json) | 64 × 224 × 512 | 18.294 | 11.127 | 1.6× |
| [UnFlow correlation](evidence/tuned-mps/unflow.json) | 256 × 48 × 160 | 168.491 | 28.161 | 6.0× |
| [SepConv adaptive convolution](evidence/tuned-mps/sepconv.json) | 51 × 51 | 738.262 | 60.604 | 12.2× |

All 12 real motion signatures selected Metal. Largest observed absolute difference against the PyTorch operator was below 7.2 × 10⁻⁷. All 13 calls used the selected path. The small synthetic filter result and the startup cost support keeping tuning opt-in.

## Comparison with other projects

### Running unchanged PyTorch scripts

The most relevant comparison for a CUDA-dependent project is whether the original entry point produces a correct result on the GPU. A tool can redirect device calls successfully and still fail when the project imports a compiled extension.

| Runtime | Documented behavior | Evidence available here |
| --- | --- | --- |
| [MetalPort](COMPATIBILITY.md) | Scoped device redirection and selected replacements for CuPy, FlashAttention, Mamba and MMCV. Single-device inference with implicit MPS fallback disabled. | Six unchanged CPU and GPU demos with two placement modes. See the [output checks](#compatibility-and-output-quality). |
| [mpsify](https://github.com/rgabhi2526/mpsify) | Patches PyTorch, reports CUDA available, handles single-device DataParallel and pinned memory, and reports CPU fallbacks. Its default AMP behavior can change precision. | The project reports pretrained model checks including ResNet and DistilBERT. We compared source checkers below. |
| [TorchDevice](https://github.com/unixwzrd/TorchDevice) | Hooks PyTorch on import, redirects between CUDA, MPS and CPU, and handles additional APIs such as streams and events. | Matched HED forward below. Other demos have separate dependencies. |

#### Matched HED inference on MPS

All five paths produced identical FP32 tensors. The spread in median latency was 0.053 ms, too small to identify a meaningful winner. The comparison uses the pinned HED class, weights and 480×320 input. Only the compatibility CLI tests above execute its entire script. This benchmark isolates the resident network forward.

| Runtime | Median setup, s | Median forward, ms | Default factory device |
| --- | ---: | ---: | --- |
| PyTorch MPS | 0.413 | 20.520 | CPU |
| MetalPort dynamic | 0.418 | 20.504 | CPU |
| MetalPort source | 0.417 | 20.510 | CPU |
| [mpsify](https://github.com/rgabhi2526/mpsify/tree/3514a37cbecaf533e663fd4926306c1afc80ebc5) | 0.415 | 20.478 | CPU |
| [TorchDevice](https://github.com/unixwzrd/TorchDevice/tree/8314b79d78822817e3db2931bdd035d1526296cc) | 0.505 | 20.530 | MPS |

[Raw runs](evidence/performance/hed-mps.json) include the 15 individual timings in each of three interleaved fresh processes per runtime, peak process RSS and convolution shapes. Rows use the median of the three process medians. Setup starts before importing torch and ends after placement, excluding interpreter launch and the first forward. One instrumented pass checked inputs, parameters, 19 convolution outputs and final output, followed by four warmups. Every timed forward synchronized the original PyTorch MPS backend. Implicit CPU fallback was disabled before importing torch for all paths. mpsify normally enables fallback when unset and disables CUDA AMP by default. TorchDevice redirects default allocations. HED uses FP32 throughout this test.

To repeat, populate the [pinned cache](REAL_MODELS.md), review and place the linked checkouts at `.cache/compare/mpsify` and `.cache/compare/TorchDevice`. Run `python benchmark_hed.py --out replay-hed`. The [harness](benchmark_hed.py) adds each checkout to its own worker's import path.

In a [saved source scan](evidence/performance/checker-comparison.json), the [mpsify checker](https://github.com/rgabhi2526/mpsify/blob/3514a37cbecaf533e663fd4926306c1afc80ebc5/mpsify/_doctor.py) flagged the FlashAttention sample and returned success for all four CuPy extension files. MetalPort v0.12 identified an adapter for each of the five files. The check used the original mpsify library list in isolation. Its runtime was never activated during the scan, so this result says nothing about its ability to execute the four extensions. File names in the record refer to the [pinned manifest](real.lock.json) or the repository examples.

### Optical flow operator on the same M5 CPU

The [upstream PWC-Net PyTorch implementation](https://github.com/sniklaus/pytorch-pwc/blob/4a92963e4059d7e57b08244ada7cc2e34234fde0/correlation/correlation_native.py) provides an independent baseline for MetalPort's correlation adapter. It is a later implementation than the CuPy demo in the compatibility suite. These [three saved trial sets](evidence/performance/correlation-cpu.json) compare one operator in milliseconds per call.

| Channels × height × width | Upstream eager | Upstream compiled | MetalPort v0.12 | MetalPort time vs compiled |
| --- | ---: | ---: | ---: | ---: |
| 196 × 7 × 16 | 1.197 | 0.540 | 0.965 | 78.7% longer |
| 96 × 28 × 64 | 10.462 | 4.581 | 3.664 | 20.0% shorter |
| 32 × 112 × 256 | 75.455 | 38.562 | 28.025 | 27.3% shorter |

Each row uses synthetic FP32 inputs, batch one, radius four, stride one and 81 output channels. Three fresh processes each performed three warmup calls and 12 timed calls per path with rotating order. These are pooled medians with one CPU thread, excluding compilation. Another workload was active. The largest absolute difference from eager PyTorch was below 3 × 10⁻⁷. The smallest shape favored compiled PyTorch in all three processes. These CPU timings cannot predict the best Metal kernel.

### Matched FastWan and FastMetal-QAD video

Median prompt-to-video latency was **88.46 s vs 120.30 s** on this Mac. The specialized FastWan runner finished 26.5% sooner, or 1.36× the throughput. Denoising took 17.9% less time. The [three pairs](evidence/performance/fastmetal-paired.json) ran in fresh processes, alternating which runner went first. Each produced 81 distinct frames at 832×480 and 16 fps, 5.0625 seconds. Each pipeline repeated its own encoded SHA-256 across runs.

| Pipeline | Total trials, s | Denoise trials, s | Median decode and export, s | MLX denoise peak | Median peak RSS |
| --- | --- | --- | ---: | ---: | ---: |
| MetalPort FastWan | 96.21, 88.46, 82.11 | 75.86, 75.39, 74.64 | 3.62 | 3.78 GiB | 11.25 GiB |
| FastMetal-QAD | 132.12, 119.72, 120.30 | 93.48, 91.88, 91.49 | 17.71 | 3.70 GiB | 20.59 GiB |

Both used the sailboat prompt, seed 108, full attention, three DMD steps, the same local tokenizer and UMT5 weights, and TAEHV without interpolation, upscaling, prompt caching or prompt enhancement. The [upstream runner](https://github.com/hao-ai-lab/FastVideo/blob/4c41c999980f4597d768342d5be3dd7dcd5d25b9/examples/inference/basic/mlx_wan_prompt_to_video.py) supports this test size, which differs from the [QAD training shape](https://huggingface.co/FastVideo/FastMetal-1.3B-QAD). See [replay instructions](RUNNERS.md#replay-the-comparison-with-fastmetal-qad).

Times use each runner's internal clock after imports through MP4 export. They include text encoding and model loading. OS file caching was uncontrolled. MetalPort saves step checkpoints. The two runners use different loading strategies and video encoders. RSS includes mapped files and CPU memory. MetalPort recorded process high-water marks through export and the upstream run used child process resource usage at exit. RSS and MLX memory overlap.

**Visual review.** At frames 0, 20, 40, 60 and 80, FastMetal kept a single boat in view with a distinct wake. FastWan showed a closer boat, foreground rails and part of a second sail crossing the frame. The lower FastWan time does not establish equal quality. FastWan uses FP16 weights and a streamed FP16 decoder. FastMetal uses an INT8 distilled checkpoint and a parallel FP32 decoder. Text handling and re-noising also differ. This comparison cannot isolate an attention kernel or a precision effect.

### Published GPU results

The projects below target individual operators, CUDA translation or a specific video pipeline. Each uses a different baseline.

| Project | Reported result | Scope |
| --- | --- | --- |
| [MPSOps](https://github.com/mpsops/mps-flash-attention) | 1.8× average attention speedup over SDPA across its tested configurations | Attention only. Its [correlation package](https://github.com/mpsops/mps-correlation) is also relevant to optical flow. |
| [flash-attn-mps](https://github.com/SuperMarioYL/flash-attn-mps) | 1.19–4.33× over the earlier SDPA path on M1 Max | Attention only. Requires PyTorch 2.14 or newer. |
| [CuMetal](https://github.com/Lulzx/cuda-metal/blob/main/docs/matmul-performance.md) | 99.8% of direct MPS throughput through cuBLAS routing and 40.1% with a translated tiled kernel | M4 Pro, FP32 matrix multiplication at 4096³. No model inference is included. |

For video, [Hao AI Lab's FastMetal-QAD tables](https://haoailab.com/blogs/fastmetal/) and the [local FastWan run](evidence/performance/fastwan-480p.json) use 832×480 output, 81 frames, three denoising steps and a lightweight decoder.

| Video pipeline | Device | Time | Peak MLX allocation |
| --- | --- | ---: | ---: |
| MetalPort FastWan FP16, dense | M5 MacBook Pro, 32 GB | 112.64 s after imports | 3.78 GiB |
| FastMetal-QAD INT8, baseline | M5 MacBook Air, 24 GB | 156.2 s | 3.70 GiB |
| FastMetal-QAD INT8, interpolated | M5 MacBook Air, 24 GB | 58.2 s | 2.71 GiB |
| FastMetal-QAD INT8, dense | M4 Max, 36 GB | 110.14 s | 3.87 GiB |

The M5 Air figures average repeated runs. The historical local figure is a single render from before the paired study. The interpolated mode synthesizes intermediate frames, reducing diffusion work. Cooling, checkpoint weights, precision and timing boundaries also differ. Use the paired runs above for the same-machine comparison.

## Language, vision and speech

These earlier specialized tests report **median milliseconds per resident request** after one warmup and five synchronized trials. CPU used four Torch threads. Timing excludes loading, tokenization, preprocessing, transfers at the request boundary and encoding. Speedup divides FP32 MPS latency by selected latency. Model links open trial records.

| Model | Selected policy | CPU FP32 | MPS FP32 | Selected | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| [Qwen2.5-0.5B-Instruct](evidence/port-qwen.json) | MLX 8-bit weights | 256.48 | 160.30 | 46.72 | 3.43× |
| [MiniLM-L6-v2](evidence/port-minilm.json) | FP16 | 3.81 | 6.02 | 2.40 | 2.51× |
| [SigLIP base patch16 224](evidence/port-siglip.json) | FP16, channels last | 100.65 | 33.29 | 11.52 | 2.89× |
| [MobileNetV2 224](evidence/port-classify.json) | Channels last | 20.22 | 6.11 | 5.83 | 1.05× |
| [YOLOS tiny](evidence/port-objects.json) | FP16 linear layers | 55.21 | 33.73 | 32.59 | 1.04× |
| [Depth Anything V2 Small](evidence/port-depth.json) | FP16 linear layers | 263.63 | 129.69 | 117.20 | 1.11× |
| [SegFormer B0](evidence/port-seg.json) | FP16 | 142.04 | 13.11 | 8.17 | 1.60× |
| [Wav2Vec2 base 960h](evidence/port-wav.json) | FP16 convolutions | 100.28 | 44.09 | 33.15 | 1.33× |
| [Whisper tiny.en](evidence/port-whisper.json) | FP32 MPS | 130.59 | 125.34 | 125.34 | 1.00× |
| [MMS-TTS English](evidence/performance/tts.json) | FP16 vocoder | 486.75 | 148.00 | 94.74 | 1.56× |

Inputs included one photo, four captions for SigLIP, four short texts for MiniLM, a short Qwen question and a LibriSpeech utterance for recognition. Qwen and Whisper include greedy generation. Wav2Vec2 ends before CTC decoding. MMS-TTS produced 5.024 seconds of audio with CPU text and flow stages. Its first call took 4.87 seconds, illustrating how warm timings can understate interactive latency.

The [model runner](port_models.py) checks numerical and task agreement and favors FP32 MPS when within 3% of the fastest passing candidate. Small gains such as 1.04× can reflect noise. The [additional input checks](evidence/performance/validation.json) show why each model needs its own quality test.

- Qwen matched the CPU greedy tokens on the additional prompt despite a 1.63% relative L2 difference in next-token logits. The speedup includes a framework change and weight quantization.
- Full FP16 changed the detection set and produced about 33% relative error on depth. Restricting FP16 to linear layers passed both checks.
- [Whisper failed an additional FP16 check](evidence/performance/whisper-rejected.json) with repeated punctuation. The selected path retains FP32.

## Mamba

The [Mamba-130M runner](mamba_lm.py) fuses the recurrent update and gating on Metal and projects only the last position to vocabulary logits. The eager path projects every position before selecting the last one. Both changes contribute to the speedup.

| Prefill tokens | CPU ms | Eager MPS ms | Tuned ms | Speedup vs MPS |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 477.42 | 11.14 | 7.73 | 1.44× |
| 128 | 606.45 | 86.25 | 16.68 | 5.17× |

After one warmup, medians used three CPU and eager trials and five tuned trials. The longer input repeated the short prompt. Both cases matched the CPU top token with relative logit error below 0.000003. In a separate 16-token greedy test, caching state reduced the remaining 15 updates from 95.15 to 74.11 ms with identical tokens. See the [prefill and decode record](evidence/mamba-lm.json).

## FastWan

### v0.14 fused normalization and rotary encoding

**FastWan took 19 min 11 s to generate 10 seconds of 720p video, saving 15.8 seconds (1.4%) against a fresh run with fusion disabled.** The two files matched byte for byte. This is one full run per path on a 10-core Apple M5 with 32 GB of unified memory, macOS 26.6.2, MLX 0.32.5 and PyTorch 2.9.1. The fused run came first. We ran a paired block benchmark between the two renders.

| Implementation | Step 1000 (s) | Step 757 (s) | Step 522 (s) | Denoising (s) | Total after imports (s) | MLX peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Fresh reference](evidence/performance/fastwan-720p-reference.json) | 377.85 | 379.89 | 380.10 | 1137.84 | 1166.36 | 4.89 GiB |
| [Fused](evidence/performance/fastwan-720p-fused.json) | 372.06 | 374.05 | 375.24 | 1121.35 | 1150.57 | 4.89 GiB |

The [comparison record](evidence/performance/fastwan-720p-pair.json) lists reference first in each pair. The same sailboat prompt, seed 108, checkpoint, FP16 projections, dense attention, TAEHV and H.264 settings produced 161 native frames trimmed to 160 at 16 fps. All three FP32 latent tensors were bit-identical. All 160 decoded RGB frames matched. The encoded files shared SHA-256 `2b53b8c8791cde955e89fc7d1157f0eb4fd6eaf86eee47e3c37ca19b779e6f45`. The kernel handled 19 chunks per projection including the final 144 tokens, for 3,420 calls across 30 layers and three steps. The full render timings include text encoding, model loading, checkpoint writes, decoding and export. The candidate ran with explicit fusion during development. Automatic selection adds a small one-time device and rounding check outside the stage timer.

The [paired block test](evidence/performance/fastwan-720p-replay.json) replayed the first complete 147,600-token transformer block with the same inputs and weights. After one warmup per path, the fused kernel won four of four alternating pairs. Median time dropped from 12.820 to 12.568 seconds (2.0%). Every output hash matched. The [older render](evidence/performance/fastwan-720p.json) also [matched exactly](evidence/performance/fastwan-720p-fusion-check.json). The fused run took 15.3% less time than that older 22 min 38 s run. Timing varied across sessions. Use the fresh pair and block timings to judge the change.

The [new kernel](metalport/mlx_rotary.py) keeps FP16 rounding before weight scaling and rounds the rotary products separately to FP32. The default applies to the tested M5 stack with dense one-head attention, 8,192-row chunks and compatible inputs. Other configurations retain the previous implementation. See the [runner guide](RUNNERS.md#fastwan-video-generation) for controls and reproduction. This changes the specialized FastWan runner only.

A separate [default-path check](evidence/performance/fastwan-480p-default-check.json) ran the staged code at 832×480 without a fusion flag. It recorded all 720 expected calls, reproduced the three saved latents and matched all 81 frames and the encoded file. This checks automatic selection and output equality. The [wheel verification](evidence/metalport-0.14.0-wheel.json) covers the installed package separately.

### Earlier dense attention layout tests

FastWan 1.3B used the same sailboat prompt, seed 108, three denoising steps, 16 fps and TAEHV decoding. The optimized layout evaluates one attention head at a time with 8,192 query rows per chunk. Every query still attends to all keys. No interpolation or upscaling was used.

| Output | Reference denoise | Optimized denoise | Total after imports | Including imports | Peak MLX allocation |
| --- | ---: | ---: | ---: | ---: | ---: |
| [832×480, 81 frames](evidence/performance/fastwan-480p.json) | 113.25 s | 92.49 s | 112.64 s | 117.87 s | 3.78 GiB |
| [1280×720, 160 frames](evidence/performance/fastwan-720p.json) | 1,381.16 s | 1,321.84 s | 1,358.30 s | 1,361.76 s | 4.89 GiB |

Totals include loading, text encoding, denoising, decoding and video encoding. MLX peak allocation excludes other frameworks and process memory. The 720p run generated 161 frames and retained 160 for exactly 10 seconds. All 160 encoded frames were distinct. Denoising accounted for 97.3% of the total after imports.

**These are individual renders.** Two [standard 480p runs](evidence/performance/fastwan-480p-references.json) took 102.90 and 141.79 seconds after imports. The optimized run fell between them. More paired trials are needed to estimate the end-to-end gain.

The [480p comparison](evidence/fastwan-480p-head1-dense-check.json) and [720p comparison](evidence/fastwan-720p-10s-head1-dense-check.json) found exact agreement at all three saved latent steps. The encoded files matched with the same lightweight decoder. At 720p the reference video came from decoding saved latents again. The comparison isolates the attention layout and leaves the quality tradeoff of TAEHV versus the larger decoder open.

A [separate interleaved test](evidence/performance/fastwan-blocks.json) timed one transformer block four times per layout. Median latency fell from 0.906 to 0.814 seconds at 32,760 tokens and from 15.769 to 13.115 seconds at 147,600 tokens. Outputs matched exactly. The 16.8% reduction for the larger block applies only to that block.

## Upscaling and 3D

| Workload | Baseline | Tuned | Quality check |
| --- | ---: | ---: | --- |
| [BasicVSR++ 4×, REDS4](evidence/performance/reds4.json) | 133.81 ms/frame | 97.20 ms/frame | RGB PSNR 32.3853 dB on both paths |
| [TripoSR, horse](evidence/performance/triposr.json) | 4.310 s | 1.436 s | 99.903% occupancy IoU |
| [TripoSR, hamburger](evidence/performance/triposr.json) | 4.317 s | 1.436 s | 99.959% occupancy IoU |
| [FCGF, 15,953 source points](evidence/performance/fcgf.json) | 37.25 ms | 16.04 ms | 415 registration inliers vs 412 for FP32 at 5 cm |

- BasicVSR++ processed four 100-frame sequences from 320×180 to 1280×720. The paired comparison used the earlier prototype and fast mode. Throughput rose from 7.47 to 10.29 frames/s. Each sequence had one synchronized pass per mode after warmup, alternating order across sequences. Timing excludes decoding, readback, scoring and encoding. RGB scores use uncropped 8-bit frames.
- TripoSR compares direct FP32 MPS sampling with the optimized path at 256³. Three alternating warm trials included encoding, density, mesh extraction and coloring, excluding input preparation, mesh readback and export. Occupancy overlap compares against the direct path.
- FCGF used two warmups and seven trials. Medians include voxelization, neighborhood maps and the feature network. The baseline used CPU maps and FP32 MPS gather. The tuned path used Metal maps and FP16 computation. Registration time is separate.

## Reproduction

From the repository root, review the [pinned upstream projects](real.lock.json) and [validation procedure](REAL_MODELS.md) before downloading and executing third-party code. Use fresh output directories.

```sh
python -m pip install '.[validation]'
python -m pip wheel --no-deps . -w dist
python validate_real.py --fetch --device cpu --wheel dist/metalport-0.13.0-py3-none-any.whl --out replay-dynamic
python validate_real.py --device cpu --placement source --wheel dist/metalport-0.13.0-py3-none-any.whl --out replay-source
```

Compare each model's `output_sha256` with the [baseline](evidence/real-cpu/results.json). To reproduce placement timing, follow [the benchmark instructions](SPEED.md) with the original v0.12 wheel and run three fresh processes. The benchmark verifies the historical wheel hash.

For specialized workloads, use the [runner setup and checkpoint instructions](RUNNERS.md). For example, after preparing the FastWan weights, run the following commands with a fresh name. Add `--standard-attention` to a separate run for the reference layout.

```sh
python fastwan_long.py --name replay-720p --width 1280 --height 720 --frames 160 --fps 16 --seed 108 --tiny
python check_fastwan_long.py outputs/replay-720p.mp4
```

The linked JSON files preserve measurements and selected checks. Some historical experiments require external fixtures or earlier harnesses. The repository excludes checkpoints and generated media. For new comparisons, record software versions, input sizes, precision, warmups and fallback behavior. Synchronize GPU work before stopping each timer and report cold startup separately from resident inference.
