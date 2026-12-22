# MetalPort performance on Apple M5

## Current M5 benchmark

On 21 December 2026 we benchmarked MetalPort 0.33.0, runtime `1a8c69717b`, on one Apple M5 with 10 GPU cores, 32 GiB of unified memory and macOS 26.6.2. Each column pair uses the same inputs and GPU. Values are median milliseconds over 21 synchronized calls after five warmups. Lower is faster. Compare within a PyTorch version. The Python versions also differ between environments.

| Workload | 2.9.1 native MPS | 2.9.1 MetalPort | 2.14.0 native MPS | 2.14.0 MetalPort | 2.15.0 native MPS | 2.15.0 MetalPort |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vision, FP32 | 1.398 | 1.409 | 1.437 | 1.452 | 1.454 | 1.463 |
| Feed-forward, FP32 | 3.874 | 3.891 | 3.864 | 3.859 | 3.865 | 3.866 |
| Dense attention, FP32, 1,024 tokens | 2.745 | 1.559 | 0.999 | 0.981 | 0.959 | 0.979 |
| Grouped attention, FP16, 1 × 4,096 | 1.388 | 0.270 | 0.251 | 0.261 | 0.258 | 0.261 |
| Grouped attention, FP16, 4 × 4,096 | 1.442 | 0.421 | 0.375 | 0.440 | 0.385 | 0.421 |
| Grouped attention, FP16, 1 × 8,192 | 8.633 | 0.570 | 1.070 | 0.569 | 1.052 | 0.561 |

At 8,192 cached tokens, a single FP16 grouped attention call ran **15.16× faster** than native MPS on PyTorch 2.9.1, **1.88× faster** on 2.14.0 and **1.87× faster** on 2.15.0. Native MPS won both 4,096-token cases on 2.14.0 and 2.15.0. These ratios use unrounded medians. The 8,192-token case also uses more heads and a larger head width than the 4,096-token cases.

On both newer builds, all three native GQA cases passed the CPU FP64 tolerance, but all three differed from the Metal kernel at the byte level. The optimizer kept Metal for those calls. It skipped native selection on 2.9.1 because of [real decode failures](benchmarks/community/REPORTS.md#m4-pro-native-decode-by-pytorch-version).

The [2.9.1 report](evidence/community/selection/m5.json) includes one FastWan render with MLX 0.32.5. The 81 frames at 832 × 480 took **94.94 seconds**, including **71.57 seconds** of denoising. The MP4 SHA-256 matched the [previous render](evidence/field/gaps/m5.json). A single run cannot establish a speedup. The [2.14.0](evidence/community/selection/m5-2.14.0.json) and [2.15.0](evidence/community/selection/m5-2.15.0.json) reports cover the six download-free cases. [Reproduce these benchmarks](benchmarks/community/README.md).

See the [community submissions](benchmarks/community/REPORTS.md) for M4 Pro, M5 Max and M5 Ultra. The [BF16 decode audit](benchmarks/community/REPORTS.md#local-reproduction-on-m5) checks actual Qwen3-VL attention calls. The FP16 and FP32 timings above cannot establish BF16 correctness. The [compiler tests](benchmarks/field/gaps/README.md) and [earlier compatibility report](benchmarks/field/CONTINUITY.md) cover separate workloads.

PyTorch 2.9.1 and 2.14.0 passed [all 29 device checks](benchmarks/community/HARDWARE.md). On 2.15.0, 28 passed. The packed FP32 projection failed the reduction check. MetalPort discarded the candidate and all three calls in a separate replay matched native output byte for byte. The [FastWan comparison](evidence/community/selection/fastwan.json) against a saved unfused run matched all three latent tensors, all 81 RGB frames and the MP4 bytes. Total time increased from 88.46 s to 94.94 s, while denoising fell from 75.39 s to 71.57 s. These renders ran at different times. Use them to check output equivalence only.

### Automatic kernel selection on two Qwen models

The [current replay](evidence/community/selection/qwen.json) uses the FP32 [eight-token decode harness](validation/round130/compare.py) with Transformers 4.57.3 and PyTorch 2.9.1. The [Qwen2.5-0.5B](evidence/round129/qwen.json) and [Qwen3-0.6B](evidence/round129/qwen3.json) reference runs each have separate native and packed output hashes. In a fresh process per model, all eight greedy IDs matched across paths. The logits and every layer’s KV cache matched their respective saved hashes for one native run and three packed runs per model.

| Packed operation | Previous threadgroup | Selected threadgroup | Median per kernel call |
| --- | ---: | ---: | ---: |
| Qwen2.5, 4,864 × 896 | 128 | 64 | 89.74 → 84.26 µs |
| Qwen3, 1,024 × 2,048 | 128 | 256 | 69.88 → 65.76 µs |

These are local calibration measurements. Most packed shapes retained 128 threads. An [earlier replay](evidence/community/hardware/qwen.json) selected different shapes for tuning and produced the same tokens, logits and KV cache hashes. Weight packing and calibration take time on the first request. For Qwen3 the first eight tokens after prefill took 958 ms with both enabled, then 108 and 111 ms reusing the cache. The two warm samples are a correctness check and do not establish a whole-model speedup.

## Model studies

**MiniMax H3 with stereo audio** · At 864×480, 124 frames took **355.00 s** versus **370.42 s** in the previous build (four pairs, median, 4.2% less time). All nine pairs across four prompts produced matching RGB, PCM and MP4 files. At 704×384 the first optimized version took **244.81 s** compared with the earlier MLX-Serve time of **273.59 s**. The two implementations produce different pixels and sound. [Settings, timings and quality checks](benchmarks/h3/README.md#apple-m5-results)

[Faster decoding](#faster-decoding-on-m5) · [Compact projections](#compact-projections-on-m5) · [First use](#checking-packed-weights-in-batches) · [Packed linear weights](#packed-linear-weights-for-decoding) · [Cache reuse](#reusing-the-key-and-value-cache) · [Tiled attention](#tiled-prefill-and-fused-decoding) · [Automatic runner](#automatic-runner) · [CUDA extensions and FP8](#cuda-extensions-and-block-fp8) · [Transfer tests](#spynet-and-attention-transfer) · [Energy efficiency](#energy-efficiency-on-apple-m5) · [Compare alternatives](#comparison-with-other-projects) · [Language, vision and speech](#language-vision-and-speech) · [Mamba](#mamba) · [FastWan](#fastwan) · [Upscaling and 3D](#upscaling-and-3d) · [Reproduction](#reproduction)

**Point Transformer** · [Parallel checks for CUDA barriers](validation/round135/README.md#segmentation-timing) reduced the median time for a 4,096-point segmentation forward pass from 1,338 to **223 ms** in dynamic placement and from 1,332 to **218 ms** in source placement. Both measurements compare MetalPort builds on this M5 with initialized weights. Logits matched byte for byte. [Samples and hashes](evidence/round135/segment.json)

**0.33 development build** · [Strided cache appends](validation/round134/README.md#cache-memory-and-latency) ran **1.89× to 2.28× faster** than v0.32 on the same M5. At a 32,512-token prefix, median latency fell from 5.810 to 3.074 ms and the kernel avoided 63.5 MiB of duplicate KV storage. Output and log-sum-exp matched byte for byte at all four lengths. These numbers cover one FP32 attention call. See [model correctness](validation/round134/README.md) and the [M5 benchmark](evidence/round134/m5.md) for separate results.

**v0.32** · [Attention training and compiler transfer](validation/round133/README.md) passed 54 attention comparisons with a CPU FP64 oracle and 40 exact Triton transfers on the M5. The largest FP32 absolute gradient error was 0.00000313. These checks measure correctness. See the [separate inference timings](evidence/round133/m5.md) for performance on this release.

**v0.22** · [Six configurations ran unchanged](benchmarks/transfer/README.md) and the wheel passed [563 tests and 400 compiler cases](evidence/transfer/comparison.json). See the [same-Mac timings for Pythia, SmolLM and YOLOv8n](benchmarks/comparison/README.md). On YOLOv8n the repeated pass took 8.95 ms per image versus 8.55 ms for mpsify.

**v0.21 compiler compatibility** · [400 of 400 cases](benchmarks/compatibility/README.md) met the numerical and device checks on both source and wheel. All five suites cleared their individual thresholds. These are pass counts, independent of latency or throughput.

**Round 123 baseline** · [Compiler transfer and direct cache reads](#compiler-transfer-and-direct-cache-reads) cover 13 newly accepted cases and 550 passing tests per build. Median cache speed ratios were 2.02× for source and 1.98× for the wheel.

**v0.20 compiler** · [Compiler extensions on M5](#compiler-extensions-on-m5) passed 13 previously rejected cases and [537 tests per build](evidence/round122/results.json). Native matrix timings varied across repetitions.

**v0.19 experimental compiler** · [521 tests](evidence/round121/results.json) passed per build. [M5 compiler results](#compiler-validation-on-m5) cover eight CUDA programs, three vLLM vision kernels and 24 fused attention cases.

**Round 120** · [506 tests](evidence/round120/results.json) passed per build. [Two-rank DeepSeek](#two-rank-deepseek), [CUDA helpers](#scalar-device-helpers), [Triton casts](#mixed-triton-rows) and [shared query reads](#shared-query-reads) cover all seven partial items.

**v0.18** · [496 tests](evidence/round119/results.json) passed from source and wheel. [Packed experts](#packed-experts-on-m5) used 75% less expert tensor storage. [Long-context attention](#long-context-attention) reached 32,768 keys. See also [CUDA extensions](#multi-output-cuda-extensions), [Liger softmax](#compiling-liger-softmax) and [multi-process inference](#sharing-one-m5).

**Round 118** · [481 tests](evidence/round118/results.json) passed in each build. [Short grouped queries](#short-grouped-queries), [loop coverage](#loop-coverage) and [separate checkpoint files](#separate-checkpoint-files) cover all seven open implementations.

**v0.17** · [466 regression tests](evidence/round117/results.json) passed from source and the extracted wheel. See the [compatibility checklist](CHECKLIST.md) for verified scopes and [dense grouped decode](#dense-grouped-query-decode) for the release measurements. Earlier timings reflect the versions tested in each study.

These measurements come from a MacBook Pro with an Apple M5, a 10-core GPU and 32 GB of unified memory. The PyTorch tests used 2.9.1. FastWan used MLX 0.32.5. The report separates two questions.

- **How much does CUDA compatibility cost?** The v0.13 CPU benchmark compares the same pretrained model with and without MetalPort. Source placement brought the one-token median overhead down to 0.2%. Its effect was small on longer inputs.
- **How fast can a tuned Mac implementation run?** Earlier GPU experiments used [specialized runners](RUNNERS.md). They change kernels, precision, layout or the amount of work. Their gains apply to those implementations and inputs.

On MPS, both placement modes passed the original six unchanged demos. The v0.15 suite covers 21 entry points. The earlier tables retain their original runtime versions and timings. HED ran within 0.2% of native PyTorch across the five median timings. The specialized FastWan runner took 26.5% less time than FastMetal-QAD on the tested prompt, with visibly different output. The measurements below cannot separate the cost of CUDA from differences in GPU hardware or establish a ranking against NVIDIA GPUs.

## Faster decoding on M5

On the base M5, v0.31 reached **5.07× native MPS** for eight warm FP32 predictions on Qwen2.5. Qwen3 reached 4.36×. With an empty weight cache the same Qwen2.5 task took 105.04 ms, or 3.21× native MPS. Initial prompt processing and shader compilation are outside both timers.

| Model and prompt tokens | Native MPS | v0.30 fresh | v0.31 fresh | v0.30 warm | v0.31 warm | Warm vs native | Warm time vs v0.30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen2.5-0.5B-Instruct](evidence/round132/qwen.json) · 4,096 | 337.60 ms | 116.80 ms | 105.04 ms | 79.77 ms | 66.61 ms | 5.07× | −16.5% |
| [Qwen3-0.6B](evidence/round132/qwen3.json) · 2,048 | 469.67 ms | 161.53 ms | 152.41 ms | 117.97 ms | 107.62 ms | 4.36× | −8.8% |
| [TinyLlama-1.1B-Chat](evidence/round132/llama.json) · 1,536 | 429.78 ms | 206.37 ms | 199.37 ms | 127.14 ms | 117.34 ms | 3.66× | −7.7% |
| [Gemma 3 270M IT](evidence/round132/gemma.json) · 1,024 | 106.99 ms | 121.02 ms | 121.85 ms | 103.93 ms | 105.07 ms | 1.02× | +1.1% |

The [test](validation/round132/README.md) rotates the three paths through all six orders after warmup. Both MetalPort paths run the same model with equivalent starting KV caches. Native MPS uses PyTorch SDPA. Qwen and TinyLlama use the compiler with KV reservation and packed weights. They won all 18 warm comparisons with v0.30. Gemma uses sliding-window SDPA with packing alone and won two of six. On Gemma a fresh cache cost more than native MPS. The extra weight cache consumed 707 MiB on Qwen2.5, 853 MiB on Qwen3, 1,480 MiB on TinyLlama and 376 MiB on Gemma.

All four models matched native greedy tokens, with relative logit L2 error below 0.000001. Logits and final KV cache hashes matched the previous MetalPort results exactly. A separate 64-token continuation reproduced the earlier hashes too. These checks cover the tested inputs. Speedups vary with batch size, software, memory pressure and prompt length.

The [experiment log](validation/round132/README.md#optimization-log) covers attention scheduling, projection storage, short cache updates, rotary embeddings and RMS normalization. The last two optimizations require matching Transformer operations. We kept PyTorch’s variance reduction because replacing it changed FP32 results.

## Compact projections on M5

With [optional weight packing](GUIDE.md#pack-weights-for-repeated-generation), v0.30 cut warm decode time by **10–15%** on both Qwen models and TinyLlama versus v0.29. All 18 paired rounds favored v0.30 on those models. The extra weight cache shrank by **22–25%** across four models. The original FP32 weights stay resident.

| Model and prompt tokens | Native MPS | v0.29 fresh | v0.30 fresh | v0.29 warm | v0.30 warm | Warm vs native | Extra MiB, old → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen2.5-0.5B-Instruct](evidence/round131/qwen.json) · 4,096 | 338.92 ms | 124.73 ms | 116.75 ms | 88.66 ms | 79.70 ms | 4.25× | 895 → 699 |
| [Qwen3-0.6B](evidence/round131/qwen3.json) · 2,048 | 471.66 ms | 175.45 ms | 163.14 ms | 131.43 ms | 117.94 ms | 4.00× | 1,137 → 853 |
| [TinyLlama-1.1B-Chat](evidence/round131/llama.json) · 1,536 | 440.13 ms | 233.92 ms | 208.68 ms | 148.78 ms | 125.94 ms | 3.49× | 1,973 → 1,484 |
| [Gemma 3 270M IT](evidence/round131/gemma.json) · 1,024 | 108.16 ms | 122.11 ms | 120.15 ms | 102.95 ms | 103.72 ms | 1.04× | 500 → 375 |

The [comparison](validation/round131/README.md) uses six balanced rounds of eight greedy FP32 predictions each. Timings exclude loading, prompt processing and initial shader compilation. Fresh timings include packing and checking the weights. Warm runs reuse them. Native MPS uses SDPA. Both MetalPort versions use the same attention implementation and share the same starting KV cache. Gemma uses SDPA throughout. The other three models use the compiler and cache reservation on the MetalPort paths. Ratios against native MPS include all enabled optimizations.

Each model produced the same eight tokens as native MPS with a maximum relative L2 difference in logits below 0.000001. The logits and final KV cache matched the earlier MetalPort hashes byte for byte, including a separate 64-token continuation. The 12-bit format retains every BF16 mantissa bit and reads exceptional groups from the source. TinyLlama switched three matrices to the checked 16-bit path. Qwen2.5 packed 24 additional matrices with bias.

**Gemma showed no consistent speed change.** Its warm median rose by 0.75% in the first run. In [repeat two](evidence/round131/gemma-2.json) it fell from 107.06 to 105.03 ms, and in [repeat three](evidence/round131/gemma-3.json) it went from 103.70 to 103.66 ms. A fresh cache was slower than native MPS on this small model. Its clearest benefit was the 125 MiB saving.

The [installed projection tests](evidence/round131/integrated.json) covered 56 combinations of real weights, bias, aligned views and batch sizes. All returned identical FP32 bits to native MPS. See the [experiment log](validation/round131/README.md) for the measured tradeoffs, including approaches that slowed down.

## Checking packed weights in batches

MetalPort v0.29 cut **33–44%** off the first eight predictions with an empty weight cache on four models. All 24 paired trials favored batched checks. The time for eight predictions with an already packed model changed by less than 0.5% in the medians. This optimization targets the first use of the weight cache.

| Model · prompt tokens | Fresh v0.28 | Fresh batched | Time saved | Warm v0.28 | Warm batched | Native MPS | Warm vs native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen2.5-0.5B-Instruct](evidence/round130/qwen.json) · 4,096 | 197.83 ms | 125.87 ms | 36.4% | 89.93 ms | 89.81 ms | 339.89 ms | 3.78× |
| [Qwen3-0.6B](evidence/round130/qwen3.json) · 2,048 | 317.78 ms | 177.10 ms | 44.3% | 131.90 ms | 132.13 ms | 478.63 ms | 3.62× |
| [TinyLlama-1.1B-Chat](evidence/round130/llama.json) · 1,536 | 346.73 ms | 232.14 ms | 33.0% | 149.37 ms | 148.97 ms | 449.64 ms | 3.02× |
| [Gemma 3 270M IT](evidence/round130/gemma.json) · 1,024 | 194.44 ms | 128.65 ms | 33.8% | 107.91 ms | 107.47 ms | 109.57 ms | 1.02× |

These are medians of six rounds on a 10-core M5 with 32 GB using PyTorch 2.9.1 and FP32. The [test](validation/round130/README.md) alternates the v0.28 weight cache, the new implementation and native SDPA in one process. Both MetalPort paths use the same model, prompt cache and attention settings. Gemma uses SDPA without the compiler. The other three use the compiler with KV reservation. The timer includes all eight model calls and greedy token choices. It starts after loading, shader warmup, prompt processing and copying the prompt cache. The [earlier measurements](#first-use-and-extra-memory) include different startup costs.

The GPU now records each matrix’s checks in a separate status word. The CPU read the decisions once for all 91–197 matrices in each tested model. Each first call still returns the PyTorch result. Only matrices that pass the weight and projection checks can be reused. Packed tensor sizes stayed the same as in v0.28. Rejected copies can occupy space within the cache budget until the next check. For Gemma the first eight predictions still took longer than native MPS, and its warm difference was small.

Both MetalPort implementations chose the same tokens as native MPS in all eight steps. Relative logit error stayed below 0.000001. The new logits and final visible KV contents matched the v0.28 hashes byte for byte on every model, including a separate 64-token generation with a different prompt. The check covers the tested inputs and software versions.

## Packed linear weights for decoding

On a 10-core M5 with 32 GB, **Qwen2.5 reached 3.71× native MPS and Qwen3 reached 3.43×** for eight warm greedy predictions. The new weight cache alone reduced those models’ time by 35.8% and 33.1% compared with MetalPort using cache reservation. The ratios against native MPS include the existing attention and KV cache improvements.

| Model · prompt tokens | Native MPS | MetalPort without packing | With packing | vs native | Time saved by packing |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen2.5-0.5B-Instruct](evidence/round129/qwen.json) · 4,096 | 338.28 ms | 141.97 ms | 91.18 ms | 3.71× | 35.8% |
| [Qwen3-0.6B](evidence/round129/qwen3.json) · 2,048 | 471.89 ms | 205.35 ms | 137.41 ms | 3.43× | 33.1% |
| [TinyLlama-1.1B-Chat](evidence/round129/llama.json) · 1,536 | 448.91 ms | 293.99 ms | 150.90 ms | 2.97× | 48.7% |
| [Gemma 3 270M IT](evidence/round129/gemma.json) · 1,024 | 106.17 ms | 108.21 ms | 102.48 ms | 1.04× | 5.3% |

The first three models use the compiler and cache reservation in both MetalPort columns. Gemma keeps PyTorch SDPA for its sliding windows and uses neither option. Its small difference varied by trial. Both Qwen models beat the 3× target in all six measured rounds on this machine. Each row uses identical weights, inputs and FP32 computation, synchronized at both ends. Medians exclude model loading, prefill, copying the starting cache and initial packing. [Reproduction and quality checks](validation/round129/README.md) cover all four checkpoints.

### First use and extra memory

| Model | First eight tokens with packing | Matrices packed | Additional resident weights |
| --- | ---: | ---: | ---: |
| Qwen2.5 | 235.89 ms | 97 | 895 MiB |
| Qwen3 | 375.63 ms | 197 | 1,137 MiB |
| TinyLlama | 853.65 ms | 155 | 1,973 MiB |
| Gemma 3 | 240.28 ms | 91 | 500 MiB |

First use includes compiling and checking the selected projections. These are single observations in a shared process. Short requests can be slower with packing enabled. The additional storage figures count packed tensor bytes. The original FP32 parameters remain resident. The cache caps the additional copies at the smaller of 2 GiB and one sixth of the MPS recommended maximum working set.

### What changed and what matched

The [Metal kernel](metalport/linear_cache.metal) reads two bytes per eligible weight instead of four. The original checkpoints store BF16 values. After loading them into FP32, the packing pass verifies that discarding the low 16 bits would lose no information. The kernel expands those values back to FP32 in registers before computing the dot product. Full-precision values that would require rounding stay on PyTorch. The first projection must also match the PyTorch output bit for bit. This is an [opt-in implementation](GUIDE.md#pack-weights-for-repeated-generation) for large bias-free, single-vector projections on the tested M5 with PyTorch 2.9.1.

All four models produced **byte-identical logits and final cache contents** with packing on and off for both the eight-token benchmark and a separate 64-token generation starting from a different prompt. The eight-token test also matched all native MPS token choices, with relative logit error below 0.000001. These tests cover the sampled inputs. They cannot guarantee equivalence for every prompt or hardware configuration.

## Reusing the key and value cache

The [optional cache setting](GUIDE.md#reuse-the-cache-during-generation) reduced time per eight generated tokens on three pretrained models. Each row compares identical FP32 weights, prompt cache and greedy token selection on the same 10-core M5 with 32 GB. The final column compares the two MetalPort settings. The v0.27 runtime has hash `b3888ee550…`. The option is off by default.

| Model · cached tokens | Native MPS | MetalPort | With `--reserve-kv` | Speedup vs native | Time saved vs default |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen2.5-0.5B-Instruct](evidence/round128/qwen.json) · 4,096 | 339.92 ms | 151.49 ms | 141.64 ms | 2.40× | 6.5% |
| [Qwen3-0.6B](evidence/round128/qwen3.json) · 2,048 | 474.54 ms | 249.36 ms | 201.29 ms | 2.36× | 19.3% |
| [TinyLlama-1.1B-Chat](evidence/round128/llama.json) · 1,536 | 439.67 ms | 294.14 ms | 285.74 ms | 1.54× | 2.9% |

Transformers normally concatenates the old keys and values with each new token. The option copies the prefix once on the first append and writes the next seven tokens into spare space. Qwen3 has a particularly large cache here. Its 28 layers hold 448 MiB of prompt keys and values, versus 96 MiB for Qwen2.5. These sizes come from the tensor dimensions. We did not measure memory traffic. TinyLlama's small gain may vary across runs.

Each median covers six trials in balanced order with implicit CPU fallback disabled. Timing includes the first reservation and all eight model calls, excluding prompt processing. Both MetalPort settings produced byte-identical logits and final cache contents. Native MPS chose the same eight tokens on each model, with small numerical differences in logits. The largest relative L2 error was below 0.000001. [Reproduction and checks](validation/round128/README.md).

## Tiled prefill and fused decoding

Measured on a 10-core Apple M5 with 32 GB, PyTorch 2.9.1 and implicit CPU fallback disabled. The [reproduction guide](validation/round127/README.md) covers precision, timing boundaries and model setup. The M5 reports were recorded before the version bump. The v0.26 wheel has the same runtime hash. Match the runtime hash beginning `fb761d3c43` when comparing these measurements.

### Processing real prompts

The [pretrained models](evidence/round127/language.json) processed 1,024 tokens in FP32. The table gives median milliseconds over five warm trials. Each path used the same checkpoint and inputs. We checked logits at the last eight positions per model. All 24 top token choices matched native MPS. The largest relative L2 error was below 0.000002.

| Model | Native MPS | New routes disabled | Automatic | Time saved vs native |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 376.00 | 377.21 | 288.66 | 23.2% |
| TinyLlama-1.1B-Chat-v1.0 | 893.75 | 893.13 | 700.49 | 21.6% |
| Gemma 3 270M IT | 152.37 | 152.70 | 153.02 | 0.4% longer |

Qwen and TinyLlama used the tiled kernel in all 24 and 22 layers respectively. Gemma's 256-wide heads stayed on the earlier path. The automatic route reads the boolean mask already supplied by Transformers. It skips groups of invisible keys.

### Individual attention calls

[Paired trials](evidence/round127/paired.json) measured batch one, eight heads of width 64. Each cell is a median of six trial medians. The new kernel accumulates FP32 softmax statistics and output vectors over 8 × 16 tiles. It needs no full score or probability buffer. An explicit mask still takes space. Unmasked dense calls require `METALPORT_TILED_ATTENTION=1` because the order of floating-point operations can affect output. Sliding windows and eligible sparse calls use automatic selection.

| Workload | Native MPS | New routes disabled | Tiled | Speedup vs native |
| --- | ---: | ---: | ---: | ---: |
| Dense FP32 · 256 tokens | 0.330 ms | 0.349 ms | 0.265 ms | 1.24× |
| Dense FP32 · 1,024 | 2.778 ms | 1.548 ms | 1.072 ms | **2.59×** |
| Dense FP32 · 2,048 | 10.383 ms | 4.975 ms | 3.236 ms | **3.21×** |
| Dense FP32 · 4,096 | 41.931 ms | 42.096 ms | 11.772 ms | **3.56×** |
| Dense FP16 · 1,024 | 1.716 ms | 1.732 ms | 1.054 ms | 1.63× |
| Dense BF16 · 1,024 | 1.707 ms | 1.809 ms | 1.053 ms | 1.62× |
| Sliding FP16 · 1,024 | 1.770 ms | 3.859 ms | 0.470 ms | 3.76× |
| Sliding BF16 · 1,024 | 1.740 ms | 3.819 ms | 0.467 ms | 3.72× |
| Sparse FP16 · 1,024 | 1.772 ms | 2.365 ms | 1.197 ms | 1.48× |
| Sparse BF16 · 1,024 | 1.781 ms | 2.905 ms | 1.185 ms | 1.50× |

At 64 tokens native took 0.226 ms and MetalPort took 0.229–0.242 ms. Neither MetalPort setting used tiling. At 4,096 tokens the previous dense path exceeded its score-buffer limit and reverted to native. Tiled results passed CPU FP64 checks on 33 rows per trial. They differ slightly from native rounding. Dense, sliding and sparse rows are independent comparisons. Native received equivalent visibility through a prebuilt dense mask for sliding and sparse tests.

### Updating the cache

Combining rotary encoding and cache writes with the grouped attention read was **1.95× to 2.52× faster** than the previous MetalPort cache API across [12 cases](evidence/round127/paired.json). Both the output and complete caches were byte-identical in the checks. A separate reduction still combines the results from different key ranges. The optimization is limited to eligible single-token, contiguous, grouped-query calls.

The [Qwen2.5 decode test](evidence/round127/decode.json) uses a different Transformers API. Eight tokens from a warmed 4,096-token cache took 152.47 ms versus 337.67 ms native, **2.21×** faster. That is effectively unchanged from v0.25 and below the 3× goal.

### Image and video checks

- **SDXL Turbo** took [1,068 ms native](evidence/round127/sdxl-native.json) and [1,061 ms automatically](evidence/round127/sdxl-auto.json) with identical image tensors. The [opt-in route](evidence/round127/sdxl-tiled.json) took 1,051 ms and changed pixels. Mean absolute error was 0.00120 on a zero-to-one scale with a maximum of 0.167. That small timing gain did not justify changing the default.
- **HunyuanVideo 1.5** matched all four prediction hashes and the final latent at 384 × 224, 17 frames and two guided steps. [MetalPort](evidence/round127/hunyuan-dynamic.json) took 10.86 s and [native MPS](evidence/round127/hunyuan-native.json) took 25.44 s. This is one denoising check per path. The speed difference comes from the existing weight unpacking path. The wider heads did not select this kernel.
- **FastWan** uses MLX. [Five schedules](evidence/round127/fastwan.json) produced identical outputs on a 32,760-token first layer. The existing 8,192-row, one-head schedule was fastest at 0.783 s. The alternatives took 0.824–0.876 s. The [81-frame 480p render](evidence/round127/m5.json) took 88.06 s and matched the [previous MP4 hash](evidence/round126/m5.json). No 720p speedup is claimed. The 10-second, 720p goal remains open.

## Dense attention and long-context generation

On the 10-core M5, FP32 attention took **1.53 ms at 1,024 tokens** and **4.96 ms at 2,048 tokens**. Both results matched native MPS exactly. The default route still uses native SDPA for short inputs, where the small dispatch cost remains visible.

| FP32 dense attention | Native MPS | Previous MetalPort | Current MetalPort | Current vs native |
| --- | ---: | ---: | ---: | ---: |
| 64 tokens | 0.224 ms | 0.230 ms | 0.228 ms | 1.8% longer |
| 256 tokens | 0.324 ms | 0.336 ms | 0.333 ms | 2.6% longer |
| 1,024 tokens | 2.723 ms | 2.745 ms | 1.526 ms | **1.78× faster** |
| 2,048 tokens | 10.452 ms | 10.470 ms | 4.958 ms | **2.11× faster** |

The [nine alternating trials](evidence/round126/fp32.json) pair native MPS and current MetalPort. The [previous development build](evidence/round125/fp32-after.json) ran separately. This is one unmasked attention call, batch one, eight heads of width 64. MetalPort uses two matrix products with softmax in between. The fast path requires equal head counts, at least 256 queries and keys, and a supported width. It limits the two FP32 score buffers to 256 MiB combined. Masks, dropout, custom scales, gradients and autocast stay on their existing paths.

Across 16 additional SDPA cases, the optimized path was faster in 15 on the [first run](evidence/round126/dense.json) and all 16 on the [repeat](evidence/round126/dense-repeat.json). Every checked output matched native MPS exactly. With 512 queries, 320 strided keys and width 128, MetalPort took 4.7% longer in one run and 0.9% less in the other. Treat that case as a tie.

### Long-context generation

For [Qwen2.5-0.5B-Instruct](evidence/round126/decode-after.json), eight greedy predictions from a warm 4,096-token cache took **152.51 ms** with MetalPort and **339.20 ms** with native MPS, a **2.22×** speedup. The compiler now lets grouped query heads share cache reads for all 192 attention calls. The [previous compiler](evidence/round126/decode-before.json) took 159.42 ms, so the new optimization reduced MetalPort's time by **4.3%**. Both builds produced identical logit hashes. Native MPS generated the same eight tokens with slightly different logits. Both paths used FP32 throughout. The medians cover eight warm trials and exclude prompt processing.

### FlashAttention adapter and padding

The adapter can now read grouped keys and values without first duplicating them for every query head. These are isolated attention calls. All times are in milliseconds.

| Queries × cached keys | Precision | Native MPS | Previous MetalPort | Current MetalPort |
| --- | --- | ---: | ---: | ---: |
| 1 × 1,024 | FP32 | 0.494 | 0.683 | 0.224 |
| 1 × 4,096 | FP32 | 1.360 | 1.867 | 0.252 |
| 4 × 4,096 | FP16 | 1.436 | 1.505 | 0.479 |
| 1 × 8,192 | FP32 | 9.276 | 13.477 | 0.471 |
| 1 × 8,192 | FP16 | 8.634 | 8.751 | 0.341 |

The 8,192-key cases use 32 query heads, four KV heads and width 128. The shorter cases use 16 query heads, four KV heads and width 64. Native FP16 uses a prebuilt boolean mask for correctness. Every timed output passed a CPU FP64 check. The [previous](evidence/round126/before.json) and [current](evidence/round126/after.json) measurements also include the compiled and padded paths.

For up to 128 keys, the compiler can write the answer directly and zero padded query rows in the same GPU dispatch. The [padded GPT-2 and Qwen3 runs](evidence/round126/models.json) matched the CPU reference at all 274 live token positions. [Reproduction steps, limits and timing boundaries](validation/round126/README.md)

## FP32 attention overhead and padded generation

The v0.24 quick test showed **3.127 ms** with MetalPort versus **2.966 ms** with native MPS at 1,024 tokens. The difference was 5.4% on that run. Repeating the same input shape with alternating test order reduced the observed gap to **0.8% on v0.24**. After reducing dispatch overhead, the gap was **0.5%**. The single quick test overstated the repeatable overhead.

| FP32 sequence length | Native before | MetalPort before | Native after | MetalPort after |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.223 ms | 0.256 ms | 0.224 ms | 0.230 ms |
| 256 | 0.325 ms | 0.350 ms | 0.325 ms | 0.336 ms |
| 1,024 | 2.752 ms | 2.774 ms | 2.731 ms | 2.745 ms |
| 2,048 | 10.576 ms | 10.552 ms | 10.426 ms | 10.470 ms |

In this earlier build, the adapter handled an eligible attention call in one placement dispatch. Native MPS still performed the FP32 attention calculation. Each cell shows the median of nine trial medians with 21 synchronized calls per trial. Last outputs in every trial were identical to native MPS. Small absolute differences at longer lengths are within ordinary run-to-run variation. [Method](validation/round125/README.md) · [Before](evidence/round125/fp32-before.json) · [After](evidence/round125/fp32-after.json)

### Pretrained GPT-2 and Qwen3

The previous compiler backend rejected padded inputs. The new path supports boolean key padding, causal alignment during cached generation and zeroed outputs for padding positions. It reuses a single compiled attention specialization across single-token decode steps. Both checkpoints ran without changing the model files. The [paired runs](evidence/round125/models.json) requested FlashAttention 2 with explicit FP32 promotion in MetalPort and standard PyTorch SDPA in native MPS. Both paths used FP32, identical inputs and the same timer boundaries.

Each column pair shows the median of seven warm calls in one fresh process. We timed [native MPS first](evidence/round125/models.json), then [reversed the order](evidence/round125/models-reversed.json). All times are in milliseconds.

| Workload | Run 1 MPS | Run 1 MetalPort | Run 2 MPS | Run 2 MetalPort |
| --- | ---: | ---: | ---: | ---: |
| GPT-2 · left-padded batch plus four cached steps | 40.09 | 37.55 | 39.96 | 37.66 |
| GPT-2 · right-padded batch | 13.09 | 12.90 | 13.16 | 13.01 |
| GPT-2 · single prompt | 8.39 | 8.55 | 8.60 | 9.03 |
| Qwen3-0.6B · left-padded batch plus four cached steps | 160.54 | 153.25 | 161.39 | 153.79 |
| Qwen3-0.6B · right-padded batch | 59.67 | 59.99 | 59.72 | 59.81 |
| Qwen3-0.6B · single prompt | 38.07 | 37.90 | 37.88 | 37.83 |

With left padding and four cached steps, MetalPort took about 6% less time for GPT-2 and 4.5–4.7% less for Qwen3. GPT-2 took 2.0–5.0% longer on a single prompt. Each path agreed with CPU eager inference on **274 of 274** top token choices in both runs. The maximum relative L2 error on logits was below 0.000003. This counts positions across reused prompts, including 24 incremental predictions.

## Shared attention cache reads

[Method and replay commands](validation/round124/README.md) · [Cache measurements](evidence/round124/layouts.json) · [Model measurements](evidence/round124/models.json) · [Native comparisons](evidence/round124/repeats.json)

On the 10-core M5, sharing key and value reads reduced the median time for eight FP16 Qwen2.5-0.5B decode steps from **112.17 to 103.38 ms** after an 8,192-token prefix. At 4,096 tokens or fewer, the differences in the tested models stayed below 1%. Logits and new cache entries matched byte for byte throughout. Both columns use MetalPort with identical pretrained weights, inputs and precision.

| Eight-token decode | Independent reads | Shared reads |
| --- | ---: | ---: |
| SmolLM-135M · 1,536-token prefix · FP16 | 98.12 ms | 98.29 ms |
| Qwen2.5-0.5B-Instruct · 4,096 · FP16 | 100.69 ms | 101.09 ms |
| Qwen2.5-0.5B-Instruct · 4,096 · BF16 | 102.35 ms | 101.65 ms |
| Qwen2.5-0.5B-Instruct · 8,192 · FP16 | 112.17 ms | 103.38 ms |

In 42 synthetic attention cases the new path was faster in all 42, with a median **1.45×** speedup over independent reads. All outputs matched exactly. The largest relative L2 difference from CPU FP64 was 0.00176 across FP16 and BF16. For the 28 padded or interleaved cache cases, reading directly was **1.96×** as fast at the median as copying both caches before each call.

### Masked FP16 attention versus native MPS

These times cover one attention operation only. They compare identical inputs, boolean masks and PyTorch calls in three fresh processes. All warmup and timed outputs were within 0.001 relative L2 of CPU FP64. An unmasked native trial failed the accuracy check and is excluded.

| Queries × keys · query/KV heads · width | Native PyTorch MPS | MetalPort dynamic | Ratio |
| --- | ---: | ---: | ---: |
| 1 × 4,096 · 16/4 · 64 | 1.391 ms | 0.273 ms | 5.10× |
| 4 × 4,096 · 16/4 · 64 | 1.437 ms | 0.432 ms | 3.32× |
| 1 × 8,192 · 32/4 · 128 | 8.667 ms | 0.560 ms | 15.47× |

## CuPy pointwise launches

[Round 26 evidence](evidence/round26/results.json) · [Replay](validation/round26/README.md)

The local build ran the [CuPy RawKernel addition example](https://docs.cupy.dev/en/stable/user_guide/kernel.html#raw-kernels) and a separate length-guarded multiply. All 18 cases matched NumPy exactly across two placements with MPS fallback disabled. At 1,048,593 FP32 elements, the guarded multiply took 0.268 ms versus 0.259 ms native in source mode and 0.270 ms versus 0.261 ms in dynamic mode. These are resident medians over eight alternating samples. The small 25-element addition was more variable, including 0.578 ms versus 0.345 ms native in dynamic mode. No consistent speed advantage was established.

Both pinned competitors stopped at the missing CuPy import when loaded before Torch. They also repeated the same RAFT-Stereo checkpoint failures in this order. No competitor speed ratio is available. All 190 tests passed. The wheel reproduced all six original project output hashes in both placement modes. Four additional splatting checks differed by at most 2.99e-7. The array and kernel cases count as operator tests only.

## Stereo correlation sampling

[Round 25 evidence](evidence/round25/results.json) · [Replay and pinned inputs](validation/round25/README.md)

The unchanged RAFT-Stereo demo previously failed on a missing `corr_sampler` when selecting `reg_cuda`. The local adapter now runs that option on the M5. The regular `reg` path was already supported, so the application count is unchanged. The same pretrained Middlebury checkpoint processed the Cones pair at 32 updates. Each forward verified 634 FP32 convolutions on MPS during the instrumented CLI run. The extension path recorded 128 sampler calls. Implicit MPS fallback was disabled.

| Placement | Original reg | reg_cuda via PyTorch gathers | reg_cuda via Metal | Latency saved vs reg |
|---|---:|---:|---:|---:|
| Source | 620.88 ms | 608.37 ms | **589.25 ms** | 5.1% |
| Dynamic | 622.78 ms | 613.35 ms | **590.40 ms** | 5.2% |

Three alternating rounds used separate processes and four synchronized resident samples per path after warmup. The corrected shader matched the gather result exactly in all six runs. Against regular CPU inference, mean absolute disparity error was 0.001714 pixels and the 99th percentile was 0.0227 pixels. One of 168,750 pixels differed by over a pixel, with a maximum of 1.048 pixels. The original regular MPS path had 0.001863 pixels mean error. These are implementation comparisons on one input, not a ground-truth accuracy benchmark.

An earlier shader allowed multiply-add contraction. Small interpolation differences grew to 2.14 pixels versus gather after recurrence. It was rejected. The selected [Metal kernel](metalport/corr_sample.metal) rounds each product separately. The [extension loader](metalport/extension_ops.py) also passed 12 independent file and inline probes and rejected 18 modified source or build contracts. Both StyleGAN2 placements preserved the fixed latent output. All 186 tests passed.

In isolated `reg_cuda` runs, mpsify hit a CUDA device type check while restoring the checkpoint. TorchDevice expected a CUDA device and received MPS. Neither reached the sampler, so no competitor latency is reported. The [evidence](evidence/round25/results.json) includes commits, errors, raw trials, process peak RSS and total process times. No direct CUDA hardware measurement was made.

## Stable row softmax

[Round 24 evidence](evidence/round24/results.json) · [Reproduction](validation/round24/README.md)

Four synthetic Triton programs exercised widths from 127 through 1,048,589 in FP32, FP16 and BF16. Of 36 comparisons across both placement modes, 34 matched native MPS exactly. The two wide FP32 cases differed by at most 1.87e-9. The 151,936-column dense FP32 source call took 0.284 ms versus 0.310 ms native. At 1,048,589 columns the masked FP32 call took 2.20 ms versus 1.04 ms native. The adapter bounds temporary tensors by revisiting chunks for maximum, sum and output. This costs time on very wide inputs.

**Precision limit.** The wide FP16 stress row summed to 1.020579 on both paths. Casting the CPU FP64 reference to FP16 reproduced every value and the same sum. For workloads requiring accurately normalized probabilities across so many nearly uniform entries, retain FP32 storage. Empty prefixes produced zero and padding guards survived. All 182 tests and 26 focused regression cases passed with implicit MPS fallback off.

## Masked matrix products

[Round 23 evidence](evidence/round23/results.json) · [Reproduction](validation/round23/README.md)

All 16 operator cases matched native MPS exactly. Against a CPU FP64 product and activation using the same inputs, the largest relative L2 error was 0.0216% for FP16 and 0.177% for BF16, including output rounding. The tests exercise three new synthetic Triton programs with random inputs, including two using real pretrained weights. They do not measure entire models or CUDA execution.

| FP16 weight and activation | Native MPS | MetalPort source | Native MPS | MetalPort dynamic |
|---|---:|---:|---:|---:|
| MiniLM query | 0.778 ms | 0.813 ms | 0.613 ms | 0.572 ms |
| Qwen gate with SiLU | 1.797 ms | 1.812 ms | 1.803 ms | 1.840 ms |

Each placement used its own paired native control. Medians cover eight synchronized, alternating calls after a first call. The sign of the MiniLM difference changed across processes. These results do not establish a consistent speedup. All 178 tests passed on the M5 with implicit fallback disabled. The five earlier Triton examples passed in both modes. The broader regression archive below predates this matrix change.

## Attention and multi-output kernels

[Round 22 results](evidence/round22/results.json) · [Reproduction](validation/round22/README.md) · [Scope](COMPATIBILITY.md#flashattention-inference) · [Checklist](CHECKLIST.md)

The local build matched native FP32 MPS output exactly in 24 attention comparisons across two checkpoints, two backends, three input shapes and both placement modes. These are test-only backend substitutions. They add no new unchanged applications to the 25-script total. No CUDA hardware was involved.

The table gives source-placement median milliseconds per forward. Each cell compares **native → adapter** within the same process over six paired trials in alternating order after warmup. Qwen used causal grouped-query attention without a KV cache. MiniLM used packed equal-length sequences. Dynamic placement and all samples are in the results file.

| Model | Batch × tokens | FlashAttention API | xFormers API |
|---|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 1 × 9 | 20.62 → 18.92 | 20.78 → 18.99 |
| Qwen2.5-0.5B-Instruct | 1 × 77 | 45.91 → 44.49 | 46.04 → 44.64 |
| Qwen2.5-0.5B-Instruct | 1 × 161 | 75.71 → 74.32 | 75.90 → 74.38 |
| MiniLM-L6-v2 | 3 × 13 | 2.94 → 5.34 | 2.80 → 3.13 |
| MiniLM-L6-v2 | 2 × 73 | 3.16 → 5.91 | 3.27 → 3.41 |
| MiniLM-L6-v2 | 1 × 191 | 3.59 → 6.14 | 3.63 → 3.84 |

Qwen was faster in these short trials. MiniLM includes a test hook, packing and, for FlashAttention, a host read of the length vector. Even with uniform sequences batched together, these costs make the short encoder calls slower. Keep native SDPA where it works. Tests of ragged segments, local attention, cache writes and empty rows used independent CPU references. They are separate from the timings above.

Two more [Unsloth definitions](validation/round22/operators.py) went from review to checked execution. Each writes three buffers. Across both placements, five lengths and three dtypes, all 60 MPS cases passed mixed absolute and relative tolerances against CPU formulas. Maximum absolute errors were 1.91e-6 in FP32, 0.000977 in FP16 and 0.0625 in BF16. Buffer guards remained intact. These are isolated gradient formulas, with no autograd session or full Unsloth run.

An independent [scan and reduction probe](validation/round22/scans.py) passed 24 cases. Maximum absolute errors were 0.000977 for the scan and 0.0000153 for energy. At 65,537 FP16 elements the source route took 0.373 ms versus 0.301 ms for native MPS. The adapter runs several PyTorch operations. It offers compatibility without a consistent speed advantage.

All 174 tests passed on the M5. The [44 original regression checks](evidence/round22/regression.json) matched prior hashes. Another 30 placement and fixture checks passed, including two MambaVision checkpoints, SPyNet, both splatting revisions, StyleGAN2 and the previous kernel probes. Splatting differed by at most 2.39e-7. The random StyleGAN2 CLI run checks execution and generated output. The fixed latent test checks the output hash. Four additional Depth Anything V2 and DINOv2 runs with optional xFormers routing reproduced the earlier hashes. Implicit MPS fallback was disabled.

## Energy efficiency on Apple M5

**How much work did one watt-hour buy?** We integrated [system power readings](evidence/energy/samples.json) over synchronized inference windows on the 32 GB MacBook Pro. Each row pools the completed outputs, joules and seconds from its own trials. Higher outputs per watt-hour and lower joules per output indicate better efficiency for the same task. The last column gives the lowest and highest individual trial rates.

| Workload and runtime | Outputs | Outputs/s | Mean W | J/output | Outputs/Wh | Trial range per Wh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BasicVSR++ · fast | 400 | 10.58 | 37.29 | 3.524 | 1,022 | 997–1,060 |
| HED · MetalPort source | 2,046 | 48.67 | 35.22 | 0.724 | 4,974 | 4,871–5,115 |
| HED · native MPS | 2,045 | 48.65 | 34.96 | 0.718 | 5,011 | 4,848–5,301 |
| HED · mpsify | 2,047 | 48.69 | 35.26 | 0.724 | 4,971 | 4,847–5,098 |
| HED · TorchDevice | 2,043 | 48.62 | 35.19 | 0.724 | 4,973 | 4,864–5,071 |
| Softmax Splatting · source | 188 | 4.43 | 32.92 | 7.435 | 484 | 478–495 |
| Softmax Splatting · tuned source | 246 | 5.80 | 34.10 | 5.874 | 613 | 605–625 |

**Upscaling.** The specialized BasicVSR++ runner upscaled 400 frames from 320×180 to 1280×720 using 0.392 Wh over 37.80 seconds. Each REDS4 clip had two 16-frame warmups followed by a single 100-frame forward. Mean RGB PSNR was 32.3853 dB. These new runs have their own timings, separate from the [earlier NVIDIA comparison](#basicvsr-on-m5-and-nvidia).

**Edge detection.** Four runtimes processed the same 480×320 input with the same HED weights and FP32 precision. We verified all 19 convolution outputs were on MPS. Final tensors were bitwise identical. Power increased between rounds in every runtime, from 33.1–34.5 W in the first to 35.9–36.1 W in the third, even though throughput held near 49 images/s. The trial ranges overlap, so the small differences do not establish an efficiency winner.

**Frame interpolation.** On the same 584×388 RubberWhale pair, selecting Metal correlation with `--tune-metal` changed resident energy from 7.44 to 5.87 J per midpoint. That is **21.0% less energy per frame** or **26.6% more frames per Wh**. All six final outputs stayed within 0.00001 of the first source output in FP32. The [one-time calibration](#tuning-frame-interpolation) is excluded, so this result applies to repeated calls in the same process.

### Power measurement method

The Mac was on AC with a charged battery. We polled the [SMC PSTR system power sensor](https://chromium.googlesource.com/chromium/src/%2B/refs/tags/143.0.7473.1/components/power_metrics/smc_internal_types_mac.h) about ten times a second. Values typically changed once a second. We used actual timestamps and trapezoidal integration, with no idle subtraction. The sensor estimates total Mac power, including display, background work and monitoring. It does not measure AC outlet losses or isolate the GPU. Display settings, thermal state and background activity can move the results. The published NVIDIA timings do not give us equivalent system power traces. Rated GPU power cannot establish a cross-device efficiency ratio.

The HED and interpolation trials used three interleaved rounds with fresh processes and MPS fallback disabled. After placement checks, timing setup and at least three extra seconds of warmup, each worker repeated complete synchronized forwards for at least 14 seconds. HED runtime order changed between rounds and the two interpolation settings alternated. All tasks excluded model loading, data preparation, readback and quality scoring. A watt-hour is 3,600 joules, so outputs per Wh equal 3,600 divided by joules per output.

[Raw results and checks](evidence/energy/results.json) · [Sensor traces](evidence/energy/samples.json) · [Reproduce or audit](validation/energy/README.md)

## CUDA extensions and block FP8

The local runner now passes **25/25 selected CUDA-dependent entry points** with both placement modes. The pinned mpsify and TorchDevice versions completed 4/25 and 0/25 in the combined tests. SAM still requires the precision option. The selection includes failures that guided development. The numbers describe these inputs and versions only. The additional isolated operator probes below do not increase the model count.

### StyleGAN2 FFHQ

The unchanged [generator script](https://github.com/rosinality/stylegan2-pytorch/blob/bef283a1c24087da704d16c30abc8e36e63efa0e/generate.py) produced a 1024×1024 PNG using [mirrored config F weights](https://huggingface.co/akhaliq/jojogan-stylegan2-ffhq-config-f/tree/992fd1a800980ec0440896efeb51ce38a2020d94). The old build and both competitors stopped when the extension loader required CUDA_HOME. The new build verified both C++ and CUDA source pairs, then executed 25 bias/activation calls and 16 filter calls per forward on MPS. No CUDA compiler was used.

For numerical comparison we replayed the original Generator with a common CPU-generated latent and the checkpoint's noise buffers. The source median was **142.78 ms** and dynamic placement took **144.31 ms**. Each is the median of three fresh-process medians, with two warmups and five synchronized forwards per process. All six MPS tensors matched bitwise. Against CPU, mean absolute error was 0.00000126, maximum error was 0.00006791 and PSNR after clipping to [−1, 1] was 118.81 dB. The CLI draws device-specific random inputs, so its PNG hashes are recorded separately.

### Triton reductions and matrix multiplication

The expression planner now handles masked FP32 block sums, minima, maxima and normalization. For the larger official tutorial kernels we used narrower structural matches. Neither the previous build nor the competitors could import Triton. Table entries are synchronized resident medians in milliseconds. Native controls compute the same formula with PyTorch on MPS. The adapter also writes to the caller's output buffer.

| Isolated operation | Source | Dynamic | Native in source trial |
| --- | ---: | ---: | ---: |
| Row softmax, 257×1024 FP32 | 0.207 | 0.229 | 0.189 |
| Row softmax, 257×1024 FP16 | 0.193 | 0.217 | 0.189 |
| GEMM, M 513, N 511, K 256, FP16 with FP32 accumulation | 0.299 | 0.325 | 0.284 |

Eight softmax inputs and four GEMM inputs per mode included odd dimensions, padded rows and transposed matrices. Maximum absolute error against CPU was 0.00000763 for softmax. All tested GEMM outputs matched exactly after FP16 rounding. Timing differences on small kernels are sensitive to dispatch and synchronization. No NVIDIA measurements were made.

### DeepSeek FP8 linear transfer

The original [DeepSeek-V3 inference linear function](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py) ran with a replacement for the reviewed Triton module. The M5 could store FP8 bytes but failed direct PyTorch arithmetic conversion. Two Metal kernels handled E4M3FN packing and unpacking. Decoding all 256 codes agreed with CPU including NaNs, and 108,450 encoding probes matched the CPU bytes. Products accumulate in FP32. The implementation caps each decoded weight chunk at roughly 32 MiB or a single row.

We exercised an incomplete final weight tile, a zero activation row, and two [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) projections with 32 embedding rows. We quantized the weights for this test only. Maximum relative L2 difference against CPU using the same quantized operands was **5.14 × 10⁻⁷** or less. The table compares against the original unquantized operands to show the separate precision cost.

| Qwen projection | Activation scale | Source ms | Dynamic ms | Relative L2 vs original |
| --- | --- | ---: | ---: | ---: |
| Query, 896→896 | FP32 | 0.554 | 0.603 | 2.49% |
| Query, 896→896 | Power of two | 0.529 | 0.603 | 2.51% |
| Gate, 896→4864 | FP32 | 1.026 | 1.185 | 3.39% |
| Gate, 896→4864 | Power of two | 1.002 | 1.045 | 3.43% |

This was an operator transfer test. It does not establish end-to-end DeepSeek support, task accuracy, or a speedup over native dense inference. The [raw evidence](evidence/round21/results.json) records checksums, fallback status, error metrics, resident samples, peak process RSS and process wall time including repeats. The [replay guide](validation/round21/README.md) includes the source pins, checkpoint provenance, comparison conditions and [earlier regression checks](evidence/round21/regression.json).

## SPyNet and attention transfer

The local build ran the original [SPyNet demo](https://github.com/sniklaus/pytorch-spynet/tree/ef759f6a5be949e4f44ff7949d2abc6f5b6f03ed) on the first attempt in both placement modes. The existing border sampler handled six pyramid levels. Both pinned comparison tools reached an unsupported MPS border operation. Across the selected CUDA-dependent scripts this brings MetalPort to **24/24**, mpsify to **4/24** and TorchDevice to **0/24**. One script, SAM, requires an explicit precision option. Most of this set informed development. It is not a blind compatibility estimate.

The other two tests probe attention. Both projects already have a non-xFormers path, so neither increases the CUDA-dependent count. These are median **milliseconds per resident FP32 forward** from three fresh processes per configuration. Each process synchronized MPS around seven forwards after two warmups. We varied order across trials. Small differences of a fraction of a millisecond are inconclusive.

| Workload | Source | Dynamic | Native MPS | mpsify | TorchDevice |
| --- | ---: | ---: | ---: | ---: | ---: |
| SPyNet Sintel Final, 1024×416 pair | 83.00 | 83.33 | CUDA-only script | Border error | Border error |
| Depth Anything V2 Small, 728×294 network input | 38.60 | 38.64 | 38.60 | 38.62 | 38.92 |
| DINOv2 ViT-S/14, two 518×518 inputs | 143.38 | 143.25 | 142.68 | 142.57 | 142.97 |

SPyNet saved a valid flow file and averaged **0.00000743 px** endpoint difference against MetalPort CPU. Depth Anything ran its unchanged CLI. Maximum absolute raw depth difference from the CPU model was 0.0000678 or less. Both DINOv2 embeddings had cosine similarity above 0.99999999 to CPU. DINOv2 used the original pretrained backbone through a test harness. TorchDevice initially mixed CPU and MPS during harness normalization. Preparing inputs before activating the runtime gave identical input hashes and a successful comparison. Successful MPS configurations produced identical saved network tensors for each workload. These checks measure agreement on selected inputs, not task accuracy.

Forcing all 12 dense attention calls through the xFormers adapter gave **54.71 ms** for Depth Anything and **142.92 ms** for DINOv2 in source mode. The 42% latency increase on depth is why optional imports keep their original path by default. With unequal query and value widths we observed PyTorch 2.9.1 MPS SDPA returning the query width. Zero-padding the narrower operand, preserving the original scale and trimming extra channels passed 72 comparisons against CPU. A further run of both pretrained models in both placement modes preserved their output hashes.

The [raw trials](evidence/round20/results.json) include per-process wall time including checks and repeats, peak process RSS, placement counts, hashes and per-forward timings. The [original 44 artifact checks](evidence/round20/regression.json) still match. MambaVision logits were identical on T and T2, and both interpolation revisions stayed within 2.69 × 10⁻⁷ of their saved outputs. See the [replay instructions](validation/round20/README.md).

## Masked Triton transfer

The old local build, mpsify and TorchDevice all stopped at the missing Triton import. The new planner lowered three isolated, unedited upstream kernel definitions to resident tensor operations. The M5 ran 60 cases across two placement modes, FP16 and FP32, and five lengths including partial blocks. Output guards stayed intact. References were CPU PyTorch formulas. There was no CUDA reference machine.

| Extracted kernel | Maximum absolute FP32 error | Maximum absolute FP16 error |
| --- | ---: | ---: |
| Triton tutorial vector addition | 0 | 0 |
| Unsloth SwiGLU forward | 9.54 × 10⁻⁷ | 0.0001221 |
| Unsloth exact GeGLU forward | 9.54 × 10⁻⁷ | 0.0002442 |

A separate [Qwen2.5-0.5B-Instruct experiment](evidence/round20/qwen.json) substituted the translated SwiGLU inside all 24 feed-forward layers in memory. The top token agreed at **60/60** prompt positions. Maximum absolute logit difference was 0.000126 or less. No generation or training was measured. Six alternating synchronized forwards per path gave these FP32 medians with KV caching off.

| Prompt tokens | Native MPS | Translated SwiGLU |
| ---: | ---: | ---: |
| 5 | 22.10 ms | 22.39 ms |
| 24 | 36.65 ms | 37.26 ms |
| 31 | 36.26 ms | 37.51 ms |

The translation adds 1.3–3.5% here. It enables supported source code when Triton is absent. Existing native Qwen operations stay unchanged. This is an operator transfer experiment, separate from running Unsloth or an unchanged CUDA-only Qwen application.

## Vision and frame interpolation

The local build adds two unchanged entry points to the [v0.15 suite](#unchanged-script-results). We count each script once across checkpoint sizes and upstream revisions. Both source and dynamic placement ran on MPS with implicit CPU fallback disabled. All [44 regression checks](evidence/round19/regression.json) across the original 21 scripts reproduced their stored outputs. The [replay guide](validation/round19/README.md) links revisions and checksums.

| Unchanged script | v0.15 | Local MetalPort | mpsify | TorchDevice |
| --- | --- | --- | --- | --- |
| [MambaVision validation](https://github.com/NVlabs/MambaVision/blob/7860a506b2eb844eaaae676f08461ce8c3c26f43/mambavision/validate.py), T and T2 | Unsupported scan layout | Both passed | Missing mamba_ssm | Missing mamba_ssm |
| [Softmax Splatting](https://github.com/sniklaus/softmax-splatting/blob/0d1e3c5a9748bb553ac00a4d35e35a3afbb60133/run.py), CUDA revision | Missing CuPy | Passed | Missing CuPy | Missing CuPy |
| [Same script, newer PyTorch revision](https://github.com/sniklaus/softmax-splatting/blob/1f3cdf3f645e063d14f48640ccb47086836cd4e1/run.py) | Untested on the wheel | Passed | CUDA checkpoint type error | CUDA checkpoint device error |

Across the 23 scripts, the local runner completed 22 without the precision opt-in and 23 with it for SAM. The pinned mpsify and TorchDevice versions completed 4 and 0 respectively. Both competitors also failed the new scripts when imported first with their default fallback settings. Missing extensions are dependency failures. This count describes these environments and commands, including the earlier six-project and nine-project trials.

**MambaVision.** The scan now accepts shared B and C tensors shaped [batch, state, length] as a single group. The T and T2 checkpoints executed 18 and 24 Metal scans respectively, including warmup. The top five classes in order matched the CPU serial scan on both 224×224 inputs. Relative L2 logit differences were 0.000214% and 0.000260%. These two Middlebury frames measure consistency only. Their folder labels are placeholders, so the script's classification accuracy is meaningless. The isolated timm 1.0.32 run used zero workers and handled checkpoint metadata itself. Both checkpoints also passed with the normal compiler settings and no harness allowlist. The upstream timm 1.0.15 configuration had separate metadata and worker issues.

**Softmax Splatting.** A Metal kernel distributes each source value to up to four neighbors using atomic additions. The CUDA revision made six splats and twelve correlation calls per midpoint. The newer revision exercised the input-only grid projection six times. For the CPU control we ran the newer upstream implementation with its own correlation and grid operators. Both M5 paths kept all 224 convolutions on device. Atomics can change low-order bits.

| Scene | CUDA revision vs CPU, float PSNR | Newer revision vs CPU | Max 8-bit difference | M5 vs actual middle frame |
| --- | ---: | ---: | ---: | ---: |
| RubberWhale, 584×388 | 126.70 dB | 124.05 dB | 1 | 45.91 dB |
| Grove2, 640×480 | 97.19 dB | 97.14 dB | 2 | 38.08 dB |

The [script traces and quality measurements](evidence/round19/cli.json) include original failures, CPU outputs by digest, per-layer counts, the two placement modes and the separate run with compiler defaults. The main comparison used eager FP32. The newer upstream revision requests compilation in its correlation module, so the default compiler check used RubberWhale as a separate trial.

### Shared operator timings

Neither competing shim could run the new CUDA scripts alone. For the following **assisted controls**, direct PyTorch, mpsify and TorchDevice received MetalPort's scan, correlation and splat functions explicitly. Video controls also loaded CUDA-tagged weights on CPU before placement. Direct PyTorch initialized the cached backwarp grid with the placement shim before timing. The timings isolate resident execution with the same operators and cannot establish standalone support. The untouched CLI tests above used no injected imports.

| FP32 forward, ms | Direct MPS | MetalPort source | Dynamic | mpsify | TorchDevice | Source setup | Source peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MambaVision T | 5.646 | 5.721 | 6.152 | 5.691 | 6.051 | 1.57 s | 876 MiB |
| MambaVision T2 | 6.808 | 6.620 | 7.490 | 6.823 | 7.123 | 1.63 s | 926 MiB |
| Softmax Splatting, RubberWhale | 224.227 | 224.551 | 226.352 | 224.535 | 225.283 | 0.65 s | 418 MiB |

[All 48 trials](evidence/round19/resident.json) used three interleaved rounds of fresh processes, one placement check, two warmups and five synchronized forwards each. We report medians of process medians. Setup ends after placement, excluding interpreter startup and first forward. RSS measures the process, including setup. Inputs were Grove2 for vision and the RubberWhale pair for interpolation. All vision logits matched the corresponding MPS script exactly. Maximum absolute pixel differences in floating-point output were below 0.000001. Small timing gaps varied by round. The same video control with PyTorch scatter took 267.916 ms versus 224.227 ms with Metal splatting, a 16.3% reduction.

### Tuning frame interpolation

In a separate [alternating comparison](evidence/round19/calibration.json), source placement with `--tune-metal` selected Metal correlation on all six input shapes. The three resident medians were 169.74, 170.97 and 169.98 ms versus 222.19, 222.84 and 222.60 ms without calibration. Median latency fell **23.6%**. The instrumented first pass rose from 377 to 778 ms including calibration, so roughly eight additional similar frames would recover the difference in a resident session. The one-shot CLI cannot amortize that cost across processes. Both scenes stayed within two 8-bit levels of the CPU control. Tuning remains opt-in.

## Custom CUDA and Triton kernels

MetalPort v0.15 ran the original [BigVGAN mel-to-waveform demo](https://github.com/NVIDIA/BigVGAN/blob/7d2b454564a6c7d014227f635b7423881f14bdac/inference_e2e.py) with `--use_cuda_kernel` and the original [Mamba generation benchmark](https://github.com/state-spaces/mamba/blob/34076d664838588a3c97727b263478ab9f621a07/benchmarks/benchmark_generation_mamba_simple.py) with two pretrained checkpoints. The upstream files and weights stayed unchanged. The local runner intercepted reviewed imports and a graph dispatcher in memory. All strict trials disabled implicit MPS fallback, forced weights-only loading and checked layer placement. We did not measure NVIDIA hardware.

### Unchanged script results

| Script | Before kernel adapters | MetalPort v0.15 | mpsify | TorchDevice |
| --- | --- | --- | --- | --- |
| BigVGAN base 22.05 kHz, 80 mel bands | Missing CUDA toolkit | Passed | Missing CUDA toolkit | Missing CUDA toolkit |
| Mamba, 130M and 370M | Missing `selective_scan_cuda` | Both passed | Missing extension | Missing extension |

Both MetalPort placement modes passed. We retested [mpsify](https://github.com/rgabhi2526/mpsify/tree/3514a37cbecaf533e663fd4926306c1afc80ebc5) and [TorchDevice](https://github.com/unixwzrd/TorchDevice/tree/8314b79d78822817e3db2931bdd035d1526296cc) with the shim imported first and the fallback variable unset. The failures persisted. The results reflect missing CUDA dependencies in these environments. Mamba failed on the scan import before the competitors could reach its Triton calls.

The suite now covers 21 distinct scripts, counting both Mamba checkpoints as one script. The [38 regression checks](evidence/round18/regression.json) reproduced every saved artifact hash from the 19 earlier scripts in both placement modes. MetalPort v0.15 passed **21/21** with the SAM precision opt-in and **20/21** without it. The pinned competitors passed **4/21** and **0/21** respectively, including four earlier missing CuPy imports per competitor. These are results for the chosen versions, argument sets and fixtures.

### Output agreement

- BigVGAN ran the new Metal activation 146 times across two LibriSpeech clips. Each output contained 44,288 samples. Both placement modes produced byte-identical WAVs. The largest difference from the upstream unfused PyTorch CPU run was one 16-bit PCM count. Signal-to-noise ratios were 87.37 and 90.84 dB. No subjective audio test was conducted.
- The official Mamba script requested CUDA graphs. A fingerprinted adapter selected its built-in eager branch. The trace recorded 96 Metal prefill scans, 672 Metal state updates and 800 PyTorch RMS normalizations for the 130M benchmark, including its initial call and three repeats. The 370M counts were 192, 1,344 and 1,568. Timing uses synchronization outside the forward. CUDA graph replay and CUDA event timing remain unsupported.
- Mamba generated eight greedy tokens from a five-token prompt. The two MetalPort modes produced identical logits for each model. Relative L2 errors against independent Transformers FP32 CPU logits were 0.162% for 130M and 0.342% for 370M. All 48 greedy token IDs agreed across the original prompt and two held-out prompts for both models combined. This is a small consistency check. It does not establish exact logit equality or long-context quality.

[Script traces, initial failures and quality](evidence/round18/cli.json) · [Held-out prompts and token IDs](evidence/round18/heldout.json) · [Reproduction, commits and checksums](experiments/next/round18/README.md)

### v0.15 release checks

The installed 0.15.0 wheel passed 140 tests on the M5. Its 54 runtime files matched the staged source. We reran BigVGAN, Mamba-130M and Mamba-370M in fresh processes with both placement modes and implicit MPS fallback disabled. All six [GPU checks](evidence/round18/wheel-mps.json) reproduced the recorded layer placements, operator counts and SHA-256 hashes of the WAV files or logits. This compares the wheel with the tested MetalPort code. CPU agreement is measured separately above. The [offline package check](evidence/metalport-0.15.0-wheel.json) also exercised the installed CLI and a subset of 69 tests.

### Resident speed with the kernel adapters

Median synchronized milliseconds per call, lower is better. A call synthesizes one two-second clip or processes the prompt and generates eight tokens with a fresh recurrent cache. Each row uses the original upstream network. File loading, tokenizer setup and export are outside the timed region.

| Network | MetalPort source | MetalPort dynamic | Source setup | Peak process RSS, source |
| --- | ---: | ---: | ---: | ---: |
| BigVGAN, 173 mel frames | 83.39 | 83.47 | 1.38 s | 561 MiB |
| Mamba-130M | 60.46 | 79.50 | 2.76 s | 1,274 MiB |
| Mamba-370M | 120.32 | 156.60 | 3.61 s | 2,650 MiB |

The source path synthesized 44,288 samples at 22.05 kHz in 83.39 ms, about 24× real time. BigVGAN's fused FP32 Metal activation reduced resident latency by **68.7%** compared with the same generator using its unfused operations on native MPS. The resulting **3.19×** speedup excludes startup. It applies to this model, input and device.

### Portable speed controls

To measure successful execution under every runtime, we separately loaded BigVGAN with its standard PyTorch activation and used Transformers 4.57.3 for Mamba. All five configurations used the same portable implementation within each row. All produced identical output hashes within each row. A portable result does not count as passing the original CUDA script.

| Portable network, ms | Native MPS | MetalPort source | MetalPort dynamic | mpsify | TorchDevice |
| --- | ---: | ---: | ---: | ---: | ---: |
| BigVGAN, unfused FP32 | 266.36 | 266.78 | 266.31 | 266.94 | 266.58 |
| Transformers Mamba-130M | 83.20 | 79.96 | 91.50 | 84.60 | 132.33 |
| Transformers Mamba-370M | 163.59 | 159.00 | 180.42 | 166.82 | 259.20 |

The two language implementations used identical checkpoint files, tokenizer, input IDs and greedy decoding. The state-spaces implementation preserves FP32 dynamics and skip parameters with FP16 projections. The Transformers control loads all weights in FP16 on MPS. The model code, precision details and cache operations differ. The timing difference between the tables cannot be attributed solely to the Metal kernels.

The [63 process records](evidence/round18/resident.json) contain all sample timings, setup, RSS, precision, route counts and numerical comparisons. We rotated order across three rounds. Each fresh process checked placement, warmed once and measured three synchronized calls. We report the median of the three process medians. Setup runs from the torch import to synchronized placement. Peak process RSS includes host allocations. The portable results and the kernel results use separate output references. The adapter benchmarks also verified that their Mamba logits matched the original script trace exactly.

## UniMatch and Swin2SR

The local build ran three more original entry points from two repositories, with implicit fallback disabled in both placement modes. Each script can also run on CPU. The GPU tests verified actual MPS input tensors, weights, intermediate layers and final outputs. No new model-specific runtime rules were needed. UniMatch imports an older Matplotlib function, so we isolated Matplotlib 3.10.1 for all runtimes.

| Original inference script | Inputs and settings | Difference from native CPU output |
| --- | --- | --- |
| [UniMatch GMFlow](https://github.com/autonomousvision/unimatch/blob/943a99006950ab6c84ea72a72beb147fdd03c19a/main_flow.py) | Two consecutive DAVIS pairs, 320×576, two scales and six refinements | Mean endpoint differences of 0.0000434 and 0.0000406 px in exported FLO files. Maximum 0.0222 px |
| [UniMatch GMStereo](https://github.com/autonomousvision/unimatch/blob/943a99006950ab6c84ea72a72beb147fdd03c19a/main_stereo.py) | One Middlebury pair, 320×480, two scales and three refinements | Mean absolute disparity difference of 0.0000756 px in the exported PFM. Maximum 0.0122 px |
| [Swin2SR classical ×2](https://github.com/mv-lab/swin2sr/blob/6f25d7689813f7dd12c5a212b638066fa71bc9e6/main_test_swin2sr.py) | All five Set5 images, full-frame inference | 69 of 1,702,368 channel values changed by one. Mean RGB PSNR against the high-resolution originals was 36.2253 dB on both devices |

These are small numerical comparisons. UniMatch predictions were resized back to the original image grids by the scripts. The stereo input is smaller than the upstream high-resolution demo. The reported differences measure agreement with the same models on CPU, without ground-truth evaluation of flow or disparity.

Both MetalPort modes passed 3/3. [mpsify](https://github.com/rgabhi2526/mpsify/tree/3514a37cbecaf533e663fd4926306c1afc80ebc5) passed both UniMatch scripts and reproduced the MetalPort FLO and PFM hashes. [TorchDevice](https://github.com/unixwzrd/TorchDevice/tree/8314b79d78822817e3db2931bdd035d1526296cc) rejected the MPS device during CUDA checkpoint restoration. Both shims failed TorchScript compilation while importing timm for Swin2SR. Retesting with each shim imported first and the fallback variable unset gave the same completion counts. We forced weights-only loading throughout.

Together with the [previous sixteen](#script-compatibility-across-sixteen-projects), the strict suite completed **19/19** locally with the SAM precision opt-in, **18/19** without it, **4/19** with mpsify and **0/19** with TorchDevice. Four cases per competitor failed on a missing CuPy import. The sample contains related projects and multiple scripts from the same repository. These counts do not predict success on an arbitrary CUDA program.

### Matched FP32 inference

Median synchronized latency in milliseconds on the M5. For this diagnostic we built networks and loaded the same CPU fixtures before enabling the runtime. The measurements cover a complete network forward and exclude CLI setup, file handling and final resizing. Each cell is the median of three fresh processes in rotated order. Each process checked placement, warmed up twice and timed five calls. All 54 trials matched their native MPS input and output hashes.

| Work per forward | Native MPS | MetalPort source | MetalPort dynamic | mpsify | TorchDevice | Source with MPS factories |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GMFlow, first DAVIS pair | 392.646 | 392.741 | 393.937 | 392.936 | 389.364 | 389.249 |
| GMStereo, Middlebury | 224.798 | 225.157 | 225.803 | 225.134 | 221.802 | 222.305 |
| Swin2SR, padded 136×136 butterfly | 537.136 | 535.170 | 537.697 | 535.478 | 530.816 | 530.431 |

Setup from PyTorch import through synchronized placement took 0.43–1.35 seconds across the medians. Median peak process RSS ranged from 370 to 527 MiB. Process memory includes host allocations. The final column forces MPS as the default for temporary tensors inside each forward only. Relative to source placement this saved 0.89% for GMFlow, 1.27% for GMStereo and 0.89% for Swin2SR. These gains are small and overlap some trial ranges.

[Script outputs and errors](evidence/round17/cli.json) · [All trials and setup measurements](evidence/round17/resident.json) · [Reproduction and asset pins](experiments/next/round17/README.md)

### When to create temporary tensors on MPS

The [opt-in Python helper](SPEED.md#local-experiment-with-temporary-tensors) compares normal placement with a scoped MPS device context. It tests for identical output bytes, a minimum 1.03× speedup and a majority of paired wins on every calibration example. The following timings come from a separate alternating run in inference mode. Each choice used six samples per path. Calibration time includes validation and those repeated forwards.

| Network | Normal median | Scoped median | Calibration | Selected |
| --- | ---: | ---: | ---: | --- |
| SwinIR-S | 145.34 ms | 137.35 ms | 2.27 s | Scoped MPS |
| GMFlow | 393.07 ms | 389.37 ms | 6.29 s | Normal |
| GMStereo | 225.01 ms | 222.44 ms | 3.59 s | Normal |
| Swin2SR | 537.72 ms | 531.37 ms | 8.57 s | Normal |

All four scoped forwards matched their reference bytes on a vertically flipped input held out of calibration. For SwinIR-S, the selected callable reduced the held-out median from 145.38 to 137.52 ms over six alternating pairs, a 5.4% reduction. At that rate it takes roughly 290 similar calls to recover the calibration cost. Use this for repeated inference. A single image is unlikely to benefit. The broader device context can affect unrelated allocations, so the CLI retains its existing defaults. See [calibration samples and held-out checks](evidence/round17/calibration.json).

## Three more vision projects

The v0.15 development build ran three more original entry points with both placement modes. SwinIR ran on the first attempt. YOLOX needed a shared fix for legacy tensor type names. Segment Anything (SAM) needed an opt-in for inferred float64 NumPy inputs. We reran the previous 13 projects in both modes and reproduced [all 26 sets of artifact hashes](evidence/round16/regression.json).

| Entry point | Tested work | MPS agreement with the upstream CPU run |
| --- | --- | --- |
| [YOLOX-S](https://github.com/Megvii-BaseDetection/YOLOX/blob/6ddff4824372906469a7fae2dc3206c7aa4bbaee/tools/demo.py) | One lossless video frame of the supplied dog photo, 640×640 detector input | Same four detections and classes. Maximum coordinate difference 0.000184 px or less. Identical decoded annotated frame |
| [SAM ViT-B](https://github.com/facebookresearch/segment-anything/blob/dca509fe793f601edb92606367a655c15ac00fdf/scripts/amg.py) | Same photo, 1024×1024 padded encoder input, 4×4 point grid in four batches | All three masks identical. Maximum change in predicted IoU or stability score below 0.000009 |
| [SwinIR-S ×2](https://github.com/JingyunLiang/SwinIR/blob/6545850fbf8df298df73d81f3e8cba638787c8bd/main_test_swinir.py) | Five Set5 images at twice their input resolution | 43 of 1,702,368 output channel values differed by one. Mean RGB PSNR against the high-resolution originals was 35.95 dB |

YOLOX profiles a separate CPU model before loading weights. All 83 convolutions on the real frame ran on MPS. Box comparisons apply the same CPU postprocessing to each set of raw predictions. The video demo also ran its own suppression and export. The original image demo waits for a keypress, so we verified the video input decoded to the same pixels. These are numerical checks on a small sample. They cannot establish detection or segmentation accuracy on a validation dataset.

PyTorch returned `torch.mps.FloatTensor` from a tensor type query and rejected that string when YOLOX used it to convert a grid. MetalPort maps supported names to device and dtype. SAM passed NumPy doubles to an MPS tensor constructor. Native MPS and both competitors rejected them. The local [input option](COMPATIBILITY.md#new-in-v015) checked all four batches for exact FP32 representability. Arbitrary float64 inputs remain unsupported. Downstream arithmetic uses FP32.

### Script compatibility across sixteen projects

The local build completed 15/16 without the precision opt-in and **16/16** with the option for SAM. The [previous four](#competitors-on-the-four-new-projects) and [first nine](#local-nine-project-comparison) contribute the earlier results. The pinned mpsify and TorchDevice versions completed 2/16 and 0/16 respectively in the strict suite. Each encountered four missing CuPy dependencies. SwinIR can run on CPU when CUDA is unavailable. The suite checks whether the requested network actually ran on MPS.

On the three new projects, each competitor failed both with implicit fallback disabled and when imported first with its default fallback settings. mpsify hit the same type string failure in YOLOX. TorchDevice placed a profiler's float64 counter on MPS. Both rejected SAM's float64 coordinates and failed TorchScript compilation while importing timm for SwinIR. All trials used weights-only loading. These results apply to the pinned package and dependency versions.

### Matched network timings

Median synchronized FP32 latency in milliseconds, lower is better. Each network and its input were prepared on CPU before enabling the runtime. This bypasses startup failures and measures only the work listed. Each successful run matched the native input and output hashes. We used three rotated rounds, fresh processes, a placement check, two warmups and five synchronized calls. Each cell is the median of three process medians.

| Work per call | Native MPS | MetalPort source | MetalPort dynamic | mpsify | TorchDevice |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOX-S before grid decode and NMS | 12.056 | 11.791 | 11.838 | 11.816 | 12.021 |
| SAM ViT-B image encoder only | 821.992 | 822.955 | 824.044 | 822.220 | 814.184 |
| SwinIR-S ×2, padded 136×136 butterfly | 150.858 | 149.560 | 152.825 | 151.452 | 138.313 |

Setup through synchronized placement took 1.00–1.22 seconds across the process medians. Median peak process RSS for the SAM encoder ranged from 1,067 to 1,078 MiB. The [individual trials](evidence/round16/resident.json) separate preparation and process memory from forward latency.

TorchDevice had the lowest SwinIR median. Its shifted-window mask was created on MPS, while the other tested source path built the mask on CPU and moved it. In a [separate paired experiment](evidence/round16/factories.json), we scoped `torch.device("mps")` to the loaded MetalPort source forward. Four alternating pairs reduced the median from 151.10 to 138.13 ms (8.6%) with identical output. This setting affects other factories too. Its effect across models is unverified, so it remains experimental.

[CLI checks, failures and output hashes](evidence/round16/validation.json) · [Reproduction and pins](experiments/next/round16/README.md)

## Four additional projects on the M5

The [published v0.14 wheel](https://github.com/Reasonic/MetalPort/tree/v0.14) ran three of four new projects unchanged in both placement modes. With the local single-device changes, all four ran on the M5. The [previous nine projects](#local-nine-project-comparison) also reproduced their earlier artifact hashes in both modes. This brings the local sample to **13 of 13**. The result applies to these pinned inputs and entry points. Two of the four new models also have native CPU paths.

| Original entry point | v0.14 GPU | Local GPU | Agreement with CPU |
| --- | --- | --- | --- |
| [MelGAN](https://github.com/seungwonpark/melgan/blob/aca59909f6dd028ec808f987b154535a7ca3400c/inference.py) speech vocoder | Passed | Passed | Two 22.05 kHz outputs, 44,288 samples each. Maximum difference one PCM count. SNR 87.23 and 89.46 dB |
| [Zero-DCE](https://github.com/Li-Chongyi/Zero-DCE/blob/e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd/Zero-DCE_code/lowlight_test.py) low-light enhancement | Passed | Passed | Six images. Three decoded JPEGs matched exactly. Across three BMPs, 32 channel values differed by one |
| [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting/blob/53d74c6826735f01f4406b5ca9075eee27bec094/inference.py) | Passed | Passed | Four three-frame chunks with recurrent state. Seven alpha and 169 RGB channel values differed by one across 12 frames |
| [RetinaFace](https://github.com/biubug6/Pytorch_Retinaface/blob/b984b4b775b2c4dced95c1eadd195a5c7d32a60b/detect.py) MobileNet 0.25 | CUDA device query failed | Passed | 26 detections on the supplied image. Matched boxes and landmarks differed by at most 0.000062 px. One displayed score differed at four decimals, so the annotated JPEG differs |

The first two CLIs hardcode CUDA and used MetalPort CPU controls. The other two used the upstream CPU options as controls. For RetinaFace, each run repeats one image 100 times. We scored the first forward with identical CPU decoding and NMS, using the demo's 0.6 display threshold. The [checkpoint mirror](https://huggingface.co/nutPace/openface_weights/tree/3844412b54706ed0a930b99589508ed3c101f39e) supplied the detector and backbone. These comparisons measure numerical agreement, without ground-truth accuracy or subjective audio quality scores.

The shared fix gives transformed code a single logical device ordinal on hosts without CUDA. A checkpoint callback that calls `storage.cuda(0)` uses the target's storage copy and keeps shared storage intact. The loader still executes the original callback. Changing device indices, a live CUDA runtime and multi-GPU replication remain outside this path. CUDA availability checks are untouched. The GPU runs disabled implicit fallback and verified layer tensors or TorchScript graph placement. The upstream detector still explicitly uses CPU postprocessing.

### Synchronized resident inference

On the 32 GB M5, we placed the original FP32 networks and inputs once, warmed each three times, then alternated the order of 12 paired samples. CPU used four PyTorch threads. The medians below exclude loading, device transfers for the initial inputs, file I/O and export. MelGAN includes waveform postprocessing, RVM resets recurrence for each 12-frame clip and RetinaFace ends at the raw predictions. The timings measure the CPU and MPS backends after placement. They do not isolate the overhead of the compatibility layer.

| Work per sample | CPU | MPS | CPU time / MPS time |
| --- | ---: | ---: | ---: |
| MelGAN, 173 mel frames | 56.18 ms | 18.73 ms | 3.00× |
| Zero-DCE, 480×640 | 269.20 ms | 21.28 ms | 12.65× |
| Robust Video Matting, 12 frames at 320×180 | 820.30 ms | 44.25 ms | 18.54× |
| RetinaFace, 1024×624 | 25.88 ms | 8.43 ms | 3.07× |

[Raw timings](evidence/round15/resident.json) · [CLI results and placement](evidence/round15/validation.json) · [Regression hashes](evidence/round15/regression.json) · [Fixtures and reproduction](experiments/next/round15/README.md)

### Competitors on the four new projects

The local MetalPort build completed **4/4** unchanged CUDA entry points with validated outputs in each placement mode. The v0.14 wheel completed **3/4**. [mpsify](https://github.com/rgabhi2526/mpsify/tree/3514a37cbecaf533e663fd4926306c1afc80ebc5) and [TorchDevice](https://github.com/unixwzrd/TorchDevice/tree/8314b79d78822817e3db2931bdd035d1526296cc) each completed **0/4**. We ran the competitors first with implicit MPS fallback disabled and again with each shim imported before PyTorch and the fallback variable unset. The same errors occurred both times. We forced weights-only loading in every run. RVM also accepts an explicit native MPS argument. All 24 native alpha and foreground PNGs matched the local MetalPort files byte for byte.

| Unchanged script | mpsify failure | TorchDevice failure |
| --- | --- | --- |
| MelGAN and Zero-DCE | Loading hit an invalid `isinstance` check on the patched CUDA device type | CUDA restore rejected `mps:0` |
| Robust Video Matting (RVM) | TorchScript rejected a wrapped function with variable arguments | Checkpoint loading rejected `mps` as a CUDA device |
| RetinaFace | Checkpoint storage attempted a CUDA allocation | Storage transfer requested the missing `torch.mps.device` |

Across these four and the [earlier nine](#local-nine-project-comparison), the strict runs completed 13/13 locally, 2/13 with mpsify and 0/13 with TorchDevice. The earlier comparison includes four missing CuPy imports for each competitor. These counts describe the selected entry points, dependencies and versions on this Mac.

#### Resident latency in milliseconds

To isolate network speed, a separate harness requested CPU checkpoint mapping, moved the FP32 inputs and networks to the GPU and kept each runtime active. We verified weights, layer tensors or frozen graph placement, and outputs on MPS with implicit fallback disabled. All successful runs matched the corresponding native input and output hashes. The eager and frozen matting outputs had different hashes, so each has its own native reference.

| Work per call | Native MPS | MetalPort source | MetalPort dynamic | mpsify | TorchDevice |
| --- | ---: | ---: | ---: | ---: | ---: |
| MelGAN, 173 mel frames | 18.341 | 18.375 | 18.326 | 18.364 | 18.253 |
| Zero-DCE, one image | 20.845 | 20.873 | 20.894 | 20.849 | 20.847 |
| RVM, 12 frames, frozen TorchScript | 37.049 | 37.091 | 37.058 | Compile error | Compile error |
| RVM, 12 frames, eager | 44.880 | 44.851 | 45.964 | 45.158 | 45.106 |
| RetinaFace, before NMS | 4.994 | 4.971 | 5.156 | 5.291 | 5.048 |

Source placement stayed within 0.5% of native median latency across all five cases. The clearest advantage here is script compatibility. Small differences often overlap the observed trial ranges. For example, RetinaFace source medians ranged from 4.888 to 5.123 ms across processes, and native medians ranged from 4.917 to 5.272 ms. Dynamic placement was 3.24% above native on RetinaFace and 2.41% above native on eager RVM.

Each cell summarizes five fresh processes with rotated order. Each process ran one placement check, three warmups and 12 individually synchronized calls. We took the median of the five process medians. The preparation interval starts before importing PyTorch and ends when the model and inputs are synchronized, before the first forward. Frozen RVM took 2.55 s to prepare natively and 2.59 s with source placement. Eager preparation ranged from 0.88 to 1.15 s across runtimes. Median peak process RSS for eager RVM ranged from 463 to 564 MiB. RSS includes host memory and cannot isolate GPU allocations.

For RetinaFace, the first harness created a mean tensor on the default device. TorchDevice placed it on MPS while the image was on CPU. We repeated all five configurations with a NumPy-backed CPU mean. The native input and prediction hashes stayed identical. The table uses only this second series. Both series remain in the evidence. For RVM, both competitors also failed scripting after isolated checkpoint loading, so we ran all five in eager mode as a separate diagnostic. These network timings exclude CLI startup, image decoding and file export.

[Trials, setup, memory, output hashes and failures](evidence/round15/competitors.json) · [Replay instructions](experiments/next/round15/README.md#compare-runtimes)

## Local nine-project comparison

These follow-up tests are outside the [published v0.13 commit](https://github.com/Reasonic/MetalPort/commit/eb245a18ccdba9375857f544cdea832c5de01d94). We used the same M5, PyTorch 2.9.1, pinned scripts and weights, original CLI defaults for CUDA and explicit `PYTORCH_ENABLE_MPS_FALLBACK=0`. We checked outputs and actual MPS layer execution. A failed full script can still have a functional network. Five projects share a maintainer. Coverage is specific to this sample.

| Unchanged entry point | v0.13 | Local | mpsify | TorchDevice |
| --- | --- | --- | --- | --- |
| PWC-Net, LiteFlowNet, UnFlow, SepConv (4) | 4 passed | 4 passed | Missing CuPy | Missing CuPy |
| HED | Passed | Passed | Passed | Export rejected `numpy(force=True)` |
| nanoGPT | Passed | Passed | Passed, FP32 | Checkpoint device error |
| [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo/tree/6e93ed2169bd858dbb43033988563f3b0bb49506) | Passed | Passed | Checkpoint device error | Checkpoint device error |
| [Restormer](https://github.com/swz30/Restormer/tree/68dc6ac472db26f16361150cb7a96a1bc87da93f) | IPC cleanup error | Passed | IPC cleanup error | DataParallel device mismatch |
| [CRAFT](https://github.com/clovaai/CRAFT-pytorch/tree/e332dd8b718e291f51b66ff8f9ef2c98ee4474c8) | Passed | Passed | Checkpoint device error | Checkpoint device error |
| Completed with validated output | 8/9 | 9/9 | 2/9 | 0/9 |

[Script evidence](evidence/next/support.json) covers dynamic and source placement for both MetalPort versions. All four missing CuPy imports per competitor are dependency failures. The two shims provide no tested substitute here. TorchDevice reached HED export but failed before writing the PNG. mpsify produced the expected PNG. Its nanoGPT run produced 100 characters and the same first top token with FP32 linear layers, while MetalPort used FP16 linear layers. No performance claim compares those precisions. This is a strict MPS comparison. Neither competitor was tested exhaustively under all fallback or AMP settings.

The local build uses the native single-module DataParallel wrapper on CPU/MPS, checks requested indices, preserves `.module` and `module.` keys and rejects multi-device requests. `ipc_collect` counts as redundant housekeeping only without an available or initialized CUDA runtime. CUDA IPC, distributed computation and multi-GPU replication are unsupported. The [test and dependency notes](experiments/next/bench/README.md) explain the isolated VGG import. No upstream files or trained parameters changed.

- RAFT-Stereo used 32 updates, regular PyTorch correlation and the Middlebury model on [Cones](https://vision.middlebury.edu/stereo/data/scenes2003/). Saved disparity differences from CPU averaged 0.00186 px, with p99 0.0296 px and maximum 1.307 px. On known ground truth pixels the MPS mean error was 0.55362 px vs 0.55383 on CPU. One scene cannot establish dataset accuracy.
- Restormer's motion model used the project's own degraded portrait, a defocus example. Two of 547,200 RGB values changed by one level against CPU (102.50 dB). This measures agreement only. The image has no paired sharp target in this test.
- CRAFT used the original `--cuda false` control and the default CUDA path with identical input. All 56 ordered eight-coordinate boxes matched exactly. No detection ground truth was used.

### Local matched resident timings

All successful timed configurations agreed with the native FP32 output, including the competitors after separate weight loading. **Milliseconds per synchronized forward**, median of three fresh-process medians. One instrumented pass checked layer placement followed by two warmups and five samples (15 for nanoGPT). The [resident records](evidence/next/resident.json) include per-run setup, process RSS, individual timings and agreement. Startup includes imports and model placement. We loaded weights with explicit CPU mapping for every runtime, removed the shared RAFT wrapper prefix for the underlying class, and compared networks independently of CLI compatibility. HED appears in the released comparison below.

| Network | Native MPS | Dynamic | Source | mpsify | TorchDevice |
| --- | ---: | ---: | ---: | ---: | ---: |
| nanoGPT, one token | 2.190 | 2.694 | 1.908 | 1.613 | 1.358 |
| RAFT-Stereo, 32 iterations | 607.77 | 608.78 | 604.17 | 604.54 | 571.14 |
| Restormer | 1011.46 | 1011.03 | 1010.32 | 1013.07 | 1010.28 |

Short nanoGPT forwards varied substantially across processes. TorchDevice had the lowest observed nanoGPT and RAFT-Stereo medians. All Restormer medians were within 0.3%. Native MPS measurements here are network controls. No native CUDA results were measured.

### Local operator comparison

[Operator measurements](evidence/next/operators.json) used three processes, three warmups, 12 alternating synchronized calls per path, identical contiguous inputs and matching output layouts. Times below are medians of per-process medians in ms. Attention used contiguous BTHD FP16, including layout conversion for BHSD providers. Noncausal calls were dense. [MPSOps attention 0.6.3](https://github.com/mpsops/mps-flash-attention/tree/41c7e20c86d1b783a4f7bb29c2db7bfe4b758c43) used its direct API and passed FP32 CPU checks (relative L2 below 0.00021). This is distinct from the optional flash-attn-mps package.

| T × H × D | Native SDPA | MetalPort SDPA | MPSOps |
| --- | ---: | ---: | ---: |
| 256 × 4 × 64 causal | 0.576 | 0.548 | 0.740 |
| 1024 × 8 × 64 | 1.650 | 1.668 | 1.678 |
| 2048 × 12 × 128 | 9.581 | 9.517 | 17.193 |

The [MPSOps correlation extension](https://github.com/mpsops/mps-correlation/tree/6dbb38c492d28e048f95f945db53695912cd78a0) built locally, but its Metal library failed at runtime on `bfloat` and `atomic_float`, even for the FP32 entry point. No MPSOps correlation speed is available. The harness divides its channel sum by C to match the channel mean. The other FP32 paths passed the same reference checks with radius four and unit stride.

| C × H × W | Native unfold | Shifted reference | Metal kernel |
| --- | ---: | ---: | ---: |
| 196 × 7 × 16 | 1.113 | 1.957 | 0.472 |
| 96 × 28 × 64 | 5.396 | 3.604 | 0.337 |
| 32 × 112 × 256 | 28.720 | 15.027 | 3.796 |

## Local optimization experiments

These are local tests after v0.13 on the same 32 GB M5. The release and its evidence remain unchanged. [Reproduction notes](experiments/next/bench/README.md) cover the scripts and local asset requirements. The later v0.14 release enables the validated FastWan kernel separately from these experiments.

### Full attention and the fused projection

**The largest reliable short-clip gain came from preserving rounding while combining RMS normalization with rotary encoding.** We used 320×192, 17 native frames, FP16 projections, full attention, 512 query rows, one head at a time, three steps and the same TAEHV decoder. Three prompts had distinct seeds. The held-out clips included a bee on a sunflower and a cyclist passing a picket fence. Each of three rounds rotated the order within each prompt. Times below cover synchronized resident denoising, excluding the text encoder, decoder and export.

| Projection | Median, nine trials | Exact final latents | Exact decoded RGB | Peak MLX |
| --- | ---: | ---: | ---: | ---: |
| Current implementation | 1.261 s | 9/9 | 9/9 | 2.82 GiB |
| Separate Metal rotary kernel | 1.177 s | 9/9 | 9/9 | 2.82 GiB |
| Fused RMSNorm and rotary | 1.178 s | 9/9 | 9/9 | 2.82 GiB |

[All short-clip trials](evidence/next/exact.json) show a 6.6% reduction for fusion. Every frame difference and every inter-frame change difference was zero. The simpler rotary kernel performed similarly. In a separate [full-length 832×480 run](evidence/next/long.json), the fused path reproduced each saved step tensor and the exact encoded MP4 from the paired benchmark. Denoising took 72.52 s and the total after imports was 80.15 s. One later run cannot establish a repeatable speedup against an earlier median. The later [720p comparison](#v014-fused-normalization-and-rotary-encoding) tests the same kernel at the longer shape.

The [original Wan 2.1 1.3B checkpoint](evidence/next/wan-control.json) also reproduced the predicted velocity and decoded one-step estimate exactly at three noise levels for an unseen hummingbird prompt and a 256×192 shape. We alternated the order. This checks another checkpoint in the same architecture. It is a predictor test without classifier-free guidance, not an independent end-to-end quality benchmark.

The first fused implementation changed the order of rounding. It looked close in isolation but the cyclist clip fell to 25.2 dB relative to the dense control. The second version follows [MLX 0.32.5 RMSNorm](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/kernels/rms_norm.metal) by rounding the normalized value to FP16 before scaling. Preventing contraction of the two rotary products into a multiply-add then removed the remaining differences in the tested tensors. See [rounding](evidence/next/rounded.json), [rotary variants](evidence/next/rotate.json), [product rounding](evidence/next/precision.json) and [combined results](evidence/next/separate.json). At 8,192 rows × 1,536 channels, the fused operator took 0.762 ms vs 6.242 ms. Operator gains do not scale directly to full-video gains.

[Experimental dispatch](experiments/next/policy.py) keeps strict execution on the reference. Optimized selection requires the exact signature, exact results, acceptable memory, a held-out check, two independent models, three or more paired trials, a 1.05× median speed ratio and wins in at least two thirds of trials. Experimental selection requires an explicit matching trial. Approximations require separate consent. The [MLX wrapper](experiments/next/norm_rope.py) canonicalizes layouts and keys by device, OS, MLX, operation, scalar semantics, shape, dtype and strides. Unsupported signatures and failed validation return to the reference. [A GPU dispatch check](evidence/next/policy.json) measured 1.805 ms including output validation vs 3.855 ms at 4,096 rows. Direct timings above bypass this guard. No general approval is stored. MLX, compiler, device and architecture changes require new validation.

### Memory, reuse and transfer

- [Resident FastWan](evidence/next/resident-video.json) took 4.765 s for a first request, 1.396 s for its repeat, then 4.665 and 3.219 s for two new prompts. Each figure is a median over three sessions. The one-entry embedding cache helps repeats. New prompts still pay for encoding. These totals end at decoded RGB. The original sampler still creates a fresh random generator for each request.
- Packed QKV alone moved repeated denoising from 1.263 to 1.257 s. Evaluating every second chunk brought it to 1.223 s. Original and packed projections coexisted, adding 424,949,760 bytes and raising the measured MLX peak from 2.82 to 3.21 GiB. All latents and RGB hashes matched. The extra memory and modest gains disfavor a default change.
- Packed FP16 QKV gave identical [MiniLM embeddings](evidence/next/minilm-transfer.json). It preserved [Qwen greedy output](evidence/next/qwen-transfer.json) but changed one prompt's logits by 0.28% relative L2. On [SigLIP vision inputs](evidence/next/vision.json) from three real images, three projected layer outputs were exact. Two of those timings differed by less than 3%. Only the projections were replaced in this vision test.
- [Fixed-capacity KV updates](evidence/next/buffers.json) kept all 32 generated tokens for both prompts. Median generation rose from 290.67 to 293.83 ms at 20 input tokens and from 304.41 to 306.60 ms at 181 tokens. MLX slice updates reserve a logical shape without guaranteeing physical in-place writes.
- Selective W8 feed-forward weights changed one of three Qwen generations. Quantizing all linear weights changed two. Simulated W8A8 changed all three, with 9.7–17.8% relative logit error. The simulation dequantized activations before the matrix product. A separate [signed INT8 Metal kernel](evidence/next/integer.json) used actual INT8 operands, INT32 sums, row scales and checked a NumPy integer reference. On the first query projection it took 0.801 vs 0.482 ms for MiniLM and 0.613 vs 0.205 ms for Qwen. MXFP8 had mixed results. None qualified. The released [FastMetal-QAD comparison](#matched-fastwan-and-fastmetal-qad-video) covers a distinct calibrated checkpoint. No training or recalibration was performed.

### Attention, pruning and interpolation

[Dense operator timings](evidence/next/dense.json) used identical random Q/K/V, synchronized execution and alternating order. With 32,760 keys, 8,192 queries and 12 heads of width 128, one head per call took **129.37 ms**. Two heads took 141.02 ms, all heads 150.19 ms and 512-row tiles 167.22 ms. Metal tensor operations on the M5 Neural Accelerators took 158.53–158.78 ms even with prepacked keys and values. They changed outputs slightly. BF16 attention also changed results and took 133.52 ms. All eight heads together won on a separate 512-token width-64 test. The preferred grouping depends on shape.

[Approximation trials](evidence/next/approx.json) used the same three prompt and seed pairs. Each variant ran once per pair with rotating order. The alternate dense control first reproduced all three short reference clips. Quality checks compare against these exact dense outputs. Short reference clips already showed bright block artifacts near the end of the sailboat and flower scenes. The comparisons measure fidelity to those references and do not certify production quality.

| Change | RGB PSNR range | Finding |
| --- | ---: | --- |
| Keep half of 4×4×4 tiles with learned gate | 7.8–11.7 dB | Altered framing and severe late breakup |
| Same tiles without gate | 7.8–11.4 dB | Similar breakup, slower than dense |
| Keep 60% of keys by token magnitude or temporal change | 7.4–10.3 dB | Changed objects, ghosting and lost detail |
| Reuse step two self-attention in step three | 17.1–21.4 dB | Faster, visible motion and texture changes |
| BF16 self-attention | 20.3–34.1 dB | Largest drift on the cyclist |
| First fused normalization kernel | 25.2–36.2 dB | Rejected in favor of preserving intermediate rounding |

[FastVideo lists FastWan as VSA-capable](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/inference/support_matrix.md). The experimental MLX implementation reloads all 30 learned compression gate matrices and biases from the cached checkpoint, scores pooled tiles per head, gathers selected keys and excludes padded positions. This is a small-shape implementation of [video sparse attention](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/attention/vsa/index.md). The large gather temporaries make it unsuitable for long clips. We have no matched CUDA sparse output to verify parity. These results apply to this implementation, sparsity and shape.

[Pretrained SepConv](evidence/next/interpolation.json) filled eight omitted odd frames in about 0.444 s after warmup. Odd-frame PSNR versus the saved native clips was 25.5–31.7 dB. Sampling only nine frames before interpolation changed the noise shape and the scene, with 7.2–8.6 dB full-clip agreement. These tests preserve the distinction between reconstruction and generating a different clip. The [comparison script](experiments/next/bench/review.py) assembles frames 1, 9 and 15 for each scene. None of these shortcuts is enabled. There is no matched M5 Max, RTX 4090 or RTX 5090 result in this experiment.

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

In a separate [native GGUF experiment](docs/QWEN4_TUNING.md), reusing shared chat context reduced median 64-token follow-up time from 4.50 to 1.52 seconds on Qwen4 UD-IQ1_S, 4.69 to 1.63 seconds on UD-IQ2_XXS and 554 to 309 ms on SmolLM2. All 27 paired responses matched token for token. The [opt-in runner](validation/gguf/README.md) also supports one-token drafting, which passed all 18 IQ2 output checks but changed the IQ1 writing sample.

[MetalPort’s optional GGUF backend](docs/QWEN4_METALPORT.md#results-on-m5) processed 16K and 32K prompts **1.97×** and **1.99×** as fast as stock llama.cpp b13044 in a new paired M5 comparison. The 32K wait for the first token dropped from 75.89 to 38.11 seconds. Decode throughput differed by less than 2% in either direction. All generated token IDs and text matched on these inputs. The [reproduction guide](docs/QWEN4_METALPORT.md#run-the-paired-benchmark) uses the installed MetalPort commands.

The [Qwen4-35B-A3B hardware comparison](docs/QWEN4_BENCHMARK.md) measures native llama.cpp on Metal separately from MetalPort. With UD-IQ4_XS, the M5 generated 36.49 tokens/s at 4K and 35.74 tokens/s at 16K. An [experimental packed sparse attention build](docs/QWEN4_SPARSE.md) processed fresh prompts at **894.3 tokens/s at 16K** and **867.8 tokens/s at 32K**. Those rates measure reading the prompt. Both run orders favored the experimental build at 32K. The 16K result varied with run order. The [GPU profiling follow-up](docs/QWEN4_STAGING.md) measures the contribution of routed expert projections and sigmoid gates.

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

## BasicVSR++ on M5 and NVIDIA

These studies all report BasicVSR++ at 720p output. The M5 result uses the specialized mixed-precision fast path. The NVIDIA numbers are published results from other implementations. Lower time per output frame is better.

| Hardware | ms/frame | Measurement |
| --- | ---: | --- |
| Apple M5, 10 GPU cores | **97.20** | [Local REDS4 results](evidence/performance/reds4.json), 10.29 frames/s, 32.3853 dB RGB PSNR |
| NVIDIA RTX 4090 | **98** | [Stream-DiffVSR, Table 3](https://arxiv.org/pdf/2512.23709v3#page=11), REDS4, 0.098 s per frame |
| NVIDIA RTX 2080 Ti | **110** | [Fuoli et al., WACV 2023, Table 3](https://openaccess.thecvf.com/content/WACV2023/papers/Fuoli_Fast_Online_Video_Super-Resolution_With_Deformable_Attention_Pyramid_WACV_2023_paper.pdf#page=7), BasicVSR++ row |
| NVIDIA V100 | **77** | [Chan et al., CVPR 2022, Table 2](https://openaccess.thecvf.com/content/CVPR2022/papers/Chan_Investigating_Tradeoffs_in_Real-World_Video_Super-Resolution_CVPR_2022_paper.pdf#page=7), BasicVSR++ baseline in the VideoLQ comparison |

The M5 processed each of four 100-frame sequences once after warmup, with resident 320×180 inputs and 1280×720 outputs. Synchronized forward time excludes media I/O, readback and scoring. The RTX 4090 paper also uses 100-frame sequences for time to first frame. We compare its per-frame column only. The papers do not establish identical precision, checkpoint, preprocessing or timing boundaries. A 0.8 ms gap between studies is too small to rank the GPUs or claim RTX 4090 parity. We have no matched NVIDIA run or RTX 5090 result.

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

## Precision on two transformers

[Round 27 evidence](evidence/round27/results.json) · [Replay](validation/round27/README.md)

Both placement modes matched the CPU decoding of every FP8 code in both formats and the encoding of 25,603 E4M3FN and 25,585 E5M2 values per overflow policy. Both matched every decoded query matrix. Only query weights were converted, using per-row scales. Inference used FP32 after conversion.

| Opt-in change | Qwen2.5 0.5B top tokens matching FP32 | MiniLM minimum pooled cosine |
| --- | ---: | ---: |
| E5M2 query weights, decoded to FP32 | 47/47 | 0.999741 |
| BF16 autocast | 44/47 | 0.999987 |

The three final Qwen predictions were unchanged in both tests. Redirected BF16 matched native MPS BF16 exactly across both models, both placements and all three prompts. Qwen BF16 logit relative L2 error reached 3.93% against FP32. In the 22-token source test, six warm calls per variant gave medians of 32.82 ms FP32, 37.13 ms native BF16 and 37.21 ms redirected BF16. The model runs used native SDPA. A separate 103-token gated precision check on the explicit attention adapter reduced peak absolute error against CPU FP32 from 0.04261 to 0.01527 by widening the attention calculation. Latency went from 0.346 to 0.421 ms. Reduced precision remains opt-in.

## Mamba-2 generation

[Round 28 evidence](evidence/round28/results.json) · [Replay](validation/round28/README.md)

The unchanged upstream Mamba-2 130M generation benchmark used 24 layers, a five-token prompt and eight greedy FP16 tokens. Each process reported the rounded mean of three generations after one warmup. CUDA graph requests took the reviewed eager path. MPS fallback was disabled.

| Placement | Process means in ms | Median | FP32 full forward on 15 tokens |
| --- | --- | ---: | ---: |
| Source | 85, 86, 85 | 85 ms | 11.14 ms |
| Dynamic | 113, 111, 111 | 111 ms | 13.03 ms |

All six MPS runs agreed with CPU on all eight tokens. FP16 logits differed by 0.104% relative L2. For two FP32 prompts, all 20 top predictions agreed and relative L2 stayed below 2.05e-6 for logits and 1.06e-6 for the concatenated states. Incremental decoding was also checked against full prefill. All eight historical Mamba-1 and MambaVision output files matched. The prior build, mpsify and TorchDevice all failed at the Triton import. There is no competitor latency for that run. The CPU control uses the Torch recurrence with MetalPort. No NVIDIA comparison was run.

## Faster R-CNN detection

[Round 29 evidence](evidence/round29/results.json) · [Replay](validation/round29/README.md)

A pretrained MobileNet V3 Large 320 FPN detector ran on one dog photograph and its mirror. A validation bridge directed the detector's ROI alignment and NMS calls through the MMCV interfaces. A dedicated Metal average ROI shader removed a large bottleneck in torchvision 0.24.1 on this M5. The full FP32 detector produced exactly the same boxes, labels and scores as native MPS in both placements. Compared with CPU the largest coordinate difference was 0.000092 pixels and the largest score difference was 4.18e-7.

| Full resident detector | Original | Mirrored |
| --- | ---: | ---: |
| Native PyTorch CPU, one process | 57.72 ms | 57.75 ms |
| Native torchvision MPS | 506.17 ms | 441.81 ms |
| MetalPort source | **22.69 ms** | **22.64 ms** |
| MetalPort dynamic | 23.38 ms | 23.26 ms |

Source placement was **22.3× and 19.5× faster** than this native MPS control. Each MPS figure is the median of three process medians, five synchronized calls per view after warmup. This compares two implementations of the same detector. It does not measure general MMCV support, accuracy on a dataset, standalone shader latency or performance against NVIDIA.

## Routing and explicit gradients

[Round 30 evidence](evidence/round30/results.json) · [Replay](validation/round30/README.md)

The previous build stopped on graph construction and lacked the native MPS 2D sampler backward operator. A checked one-replay wrapper now runs its existing eager call. Source placement measured 0.0385 ms versus 0.0376 ms explicitly eager for a state update. Six repeated updates preserved the same state object, values and next random draw. No actual CUDA graph was captured.

Direct sampler gradients on 2×8×47×64 inputs and 35×50 output grids took 0.317 ms bilinear and 0.260 ms nearest in source mode, 0.270 and 0.242 ms in dynamic mode. These are medians of seven synchronized batches of 20 calls including coordinate checks. Peak absolute error was 0.0000611 or less. The suite also checks three geometries, both alignments and three padding modes against CPU autograd. All six earlier Mamba-2 and interpolation regression checks passed.

### DeepSeek-V3 component results

Real layer 3 router weights and correction bias occupied 3,671,040 bytes of the first official shard. The unchanged upstream gate took 64 generated feature vectors, choosing eight of 256 experts each. All 512 FP32 choices matched CPU in order. BF16 selected the same sets for all 64 rows and matched 487 of 512 ordered positions. With stable top-k enabled on both devices, all 512 matched in order. The ordering policy can change outputs and adds full sorts. It is opt-in.

A separate three-layer transformer used generated parameters, one dense block, two mixture-of-experts blocks and both naive and absorbed latent attention. Both FP32 implementations matched all 88 incremental expert selections and all 14 top tokens. Native BF16 absorbed attention selected different experts at an exact tie of 0.431640625. Stable ordering restored 88/88 incremental choices. Relative L2 error for incremental logits dropped from 3.49% to zero against CPU using the same policy. Full prefill still differed by 0.304% and its cache by 0.093%. Source placement took 13.92 ms for stable BF16 absorbed prefill versus 2.35 ms on CPU for this small configuration. The five-call medians are diagnostic. There is no full-checkpoint throughput or pretrained language quality result.

## Restricted CUDA source compilation

[Round 31 evidence](evidence/round31/results.json) · [Replay](validation/round31/README.md)

Three previously rejected examples exercised a guarded arithmetic expression, shared tile reversal and a circular neighbor operation. Both placements passed all 18 cases with implicit fallback disabled. Peak absolute error versus NumPy was 4.77e-7 for the fused expression. Both shared examples were exact on the measured inputs. The large arithmetic case with 1,048,587 values took 0.719 ms compiled versus 1.737 ms in native tensor operations in source mode, and 0.282 versus 0.516 ms in dynamic mode. The compiled path reused the output. Timing varied substantially between processes and small cases could lose. The test measures operator latency only. Both competing runtimes stopped at the missing CuPy import. There is no NVIDIA hardware control.

## Triton constexpr specialization

[Round 32 evidence](evidence/round32/results.json) · [Replay](validation/round32/README.md)

The two unchanged upstream SwiGLU and GeGLU definitions now accept both LONG_INDEXING modes on verified lengths. All 60 pairs matched exactly between flags across two placements, three dtypes and five sizes. The CPU reference comparison uses the original dtype-specific tolerances. At 98,304 FP32 values, the source SwiGLU median was 0.272 ms with the flag off and 0.277 ms with it on over six calls per variant. This expands supported control flow. No speedup or large-address support is claimed.

## Generated tensor bindings

[Round 33 trials](evidence/round33/results.json) · [Replay](validation/round33/README.md)

Three previously rejected bindings passed 24 checks. Worst absolute error versus the FP32 CPU expression was 9.54e-7. At 1,048,583 values the source-placement inline blend measured 0.380 ms versus 0.787 ms for ordinary MPS tensor expressions. The same operation through a file binding measured 0.335 ms versus 0.443 ms. Separate processes and measurement order affect these short timings. All 12 earlier extension calls passed and all 18 invalid source or option combinations were rejected. These are synthetic launch checks without a native CUDA control.

## Quantized nanoGPT

[Round 34 measurements](evidence/round34/results.json) · [Replay](validation/round34/README.md)

The pretrained six-layer character model ran with 24 serialized linear projections per format. Both MPS placements produced identical logits to each other and matched the generated tokens from their corresponding CPU controls. Checkpoint formats were tested through an explicit loader. This is separate from the unchanged CLI count.

| Projection format | Matching quantized CPU tokens | Matching original FP32 tokens | Relative logit L2 vs matched CPU |
| --- | ---: | ---: | ---: |
| NF4 with nested scales | 24/24 | 24/24 | 3.35e-7 |
| FP4 | 24/24 | 15/24 | 3.23e-7 |
| Row INT8, threshold 3 | 24/24 | 24/24 | 0.492% |

These are short greedy trajectories. Once a token differs, later predictions see a different context. Four-bit weights decode to FP32 before inference. INT8 products are emulated. A dense outlier mask avoided synchronizing for every variable-length list of columns. Ten alternating resident trials reduced source placement median latency from 32.04 to **7.04 ms** and dynamic placement from 35.37 to **8.14 ms**. The largest logit change between those approaches was 0.0000334. INT8 remained slower than the dense model. No quantization is enabled by default.

## Packed Qwen projections

[Round 35 evidence](evidence/round35/results.json) · [Pinned checkpoints and replay](validation/round35/README.md)

A Metal unpacker restored all 168 GPTQ v1 projections and all 168 AWQ GEMM projections in two official Qwen2.5 0.5B Instruct checkpoints. Every restored FP32 matrix matched the independent NumPy decoder exactly in both placements. Each model matched its own CPU control for all 16 greedy tokens across two prompts. Logit relative L2 errors were 4.51e-6 or less for GPTQ and 5.33e-6 or less for AWQ.

| Format | Unpack once, source | Source forward medians | Dynamic forward medians |
| --- | ---: | ---: | ---: |
| GPTQ v1 | 215 ms | 31.19 and 31.96 ms | 31.80 and 32.65 ms |
| AWQ GEMM | 188 ms | 31.12 and 32.41 ms | 31.62 and 32.37 ms |

Unpack timings include validation and projection transfer. They exclude loading files and copying dense parameters into the model. Resident forwards use FP32. These are storage compatibility results. They do not show native INT4 arithmetic or compressed resident memory.

For Marlin, the original upstream packer converted three Qwen gate projections using both 128-wide and full-row groups. All six restored matrices matched their references exactly. Maximum absolute projection error was below 3.58e-6. Full Marlin model generation remains untested.

## Paged and sparse attention

[Round 36 evidence](evidence/round36/results.json) · [Replay](validation/round36/README.md)

On synthetic hidden states projected through Qwen's first attention layer, the paged adapter rotated and appended four tokens at lengths 254, 510 and 1,022. The source median was 4.39 ms versus 2.41 ms for preassembled dense inputs. Extra live tensor allocations sampled at dispatch boundaries were 9.76 versus 7.21 MiB. This comparison includes rotation and cache updates on the paged side only. Metadata validation and per-sequence gathering add overhead.

The sparse test selected two 64-key blocks per 64-query tile out of 4,096 keys. The dense control masked the same omitted positions. In source mode, the sparse median was **1.18 ms versus 5.68 ms** with 4.37 versus 32.88 MiB of sampled additional live tensors. Dynamic medians were 1.24 versus 5.72 ms. These samples do not measure absolute peak memory. Sparse results require an explicit sparsity pattern. They do not imply lossless pruning of dense attention.

Uncentered FP32 dense and sparse calculations reached 0.000139 maximum absolute error against an FP64 reference. Subtracting a shared key offset before the dot products reduced the sparse error to 0.00000561 and the masked dense error to 0.00000740. The benchmark uses centering for both. The new behavior is local to the explicit FP32 sparse helper.

## Contended scatter on point clouds

[Round 37 data](evidence/round37/results.json) · [Replay](validation/round37/README.md)

The 15,953-point input produced 1,274 occupied voxels. Sparse convolution after mean pooling differed from the FP64 coordinate reference by at most 6.74e-7. In a stress test, all points contributed to a single three-channel destination. Source-placement medians were 0.650 ms for unordered atomic writes and 0.934 ms with deterministic algorithms enabled. Atomic outputs varied. Across both placements the largest observed absolute differences from CPU were 0.462 for atomic and 0.032 for ordered accumulation on these large sums. The ordered result was identical over nine calls per placement and had relative L2 error below 8.8e-7. This tests repeatability on this M5.

## Default queue and interchange

The [MPS checks](validation/round38/README.md) ran in source and dynamic placement with implicit fallback disabled. Before the change the CUDA event constructor failed, and live tensor memory reported zero during a 4,194,304-byte allocation. Both placements now observed 0 → 4,194,304 → 0 bytes. Five intervals each tested eight 1024-square matrix products, a queue wait, release of an intermediate, a dependent add and completion checks. The GPU output passed against the reference. [Individual wall times](evidence/round38/results.json) include synchronization. The native timed-event call stalled in elapsed time after completion queries passed. Timed events remain disabled.

The same run exported a pretrained MiniLM projection to ONNX and ran it with ONNX Runtime CPU. Both PyTorch MPS placements differed by at most 5.73e-6. This tests interchange for a single operation. No TensorRT engine, GPU ONNX provider or CUDA graph was executed. The installed MPS interface exposes one device, with no independent stream or graph class in this build.

## FP8 arithmetic versus dense projections

[Round 39](validation/round39/README.md) used the first Qwen and MiniLM query projections with 1 or 256 rows. Source and dynamic modes each ran 12 comparisons. The original MPS `aten::_scaled_mm` call failed. The new path and the existing blocked operator matched independently scaled FP8 CPU arithmetic to 5.97e-7 maximum absolute error. The two inputs are already quantized when timing starts. Both paths include decoding and FP32 products. Dense controls use the original unquantized matrices.

| Storage and scaling | Time divided by dense time | Relative L2 error against dense |
| --- | ---: | ---: |
| E4M3FN rows | 1.03–1.48× | 3.50–5.24% |
| E5M2 rows | 0.95–1.37× | 7.15–14.28% |
| E4M3FN blocks | 1.63–3.30× | 3.62–5.01% |

For 256 Qwen rows, row-scaled operands took 1,036,800 bytes versus 4,128,768 bytes for dense FP32. Decoding also allocated 4,128,768 bytes of FP32 operands before the product. These are tensor sizes, excluding workspaces. Source E4M3FN took 0.427 ms versus 0.329 ms dense. Packed storage saves space at rest. There is no repeatable acceleration here. [All trials and byte counts](evidence/round39/results.json).

## Single-device training

The [training fixture](validation/round40/README.md) ran 64 AdamW updates on a linear projection of warped features. A separate CPU loop used standard PyTorch. Each MPS mode executed 192 Metal backward calls across both precisions and checkpoint reruns. Initial gradient differences were at most 1.05e-7. Final parameter and optimizer differences were at most 5.97e-8 for FP32 and 0.000719 for mixed BF16. In both modes, restoring step 32 reproduced the remaining 32 losses, final weights, moments and step counters exactly on this fixture.

| Precision | First loss | Last loss | Source step | Dynamic step |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 0.29765 | 0.00009115 | 1.042 ms | 1.014 ms |
| BF16 linear, FP32 warp and loss | 0.29765 | 0.00009734 | 1.045 ms | 1.094 ms |

Medians exclude the first four steps. Timings include forward, backward and update with synchronization. The fixed input and grid received gradients, and the optimizer updated only the linear parameters. [All losses, timings and state errors](evidence/round40/results.json). This synthetic exercise does not establish training quality for a pretrained model.

## SAM 2.1 image segmentation

A pretrained SAM 2.1 Hiera Tiny image forward produced six 500×500 masks for two point prompts on one photo. Native MPS, both previous MetalPort modes, mpsify and TorchDevice all differed from CPU on **47,475 of 1,500,000 mask pixels** with PyTorch SDPA. The worst intersection over union was 0.066. These timings are excluded from speed comparisons.

A short, strided query caused the discrepancy. Six of 20 independent FP32 attention cases reproduced it. Making only the query contiguous fixed all 20. Copying only the keys and values left the discrepancy. The [local guard](COMPATIBILITY.md#short-query-layout) in dynamic placement and source placement with `external_sdpa=True` gave **zero differing mask pixels**. The logits still differed by up to 0.000283. Median times were 238.39 ms source and 239.35 ms dynamic. Short-input checks on Qwen preserved all 42 top predictions per mode and MiniLM minimum cosine exceeded 0.999999.

Using Transformers eager attention, every runtime matched the six CPU masks. All runtime medians fell within 0.7% of one another.

| FP32 eager attention | Median resident forward |
| --- | ---: |
| Native MPS | 221.02 ms |
| MetalPort source | 221.20 ms |
| MetalPort dynamic | 221.96 ms |
| mpsify | 220.97 ms |
| TorchDevice | 222.35 ms |

Three interleaved processes per runtime, each with one warmup and three synchronized forwards. Setup excludes preprocessing and imports. Image, prompt and model input digests match. TorchDevice needed isolated Accelerate 1.11.0 for loading and an independent CPU transfer for comparisons. Measurements use unmodified Transformers model code and a CUDA placement caller. This is a separate transfer test from the 25-script suite. It measures agreement on one image, without a ground-truth accuracy claim. [Reproduction](validation/round41/README.md) and [raw trials including failed outputs](evidence/round41/results.json).

## Splatter Image Gaussian rendering

The [unchanged upstream predictor and renderer](validation/round42/README.md) processed one backpack image into 16,384 Gaussians. Both MetalPort placements matched every CPU radius and visibility decision in three 128×128 views. FP32 RGB differences are measured against a CPU predictor and the PyTorch compositor. Radii share the projection formula across both implementations. This is a CPU consistency check, without an NVIDIA reference.

| Operation | Source | Dynamic | Image PSNR |
| --- | ---: | ---: | ---: |
| Predict the scene once | 154.41 ms | 154.34 ms | — |
| Render front view | 6.45 ms | 6.80 ms | 130.50 dB |
| Render 35° | 6.17 ms | 6.47 ms | 102.95 dB |
| Render −60° | 6.17 ms | 6.43 ms | 88.74 dB |

The maximum absolute RGB error was 0.00513 on a unit scale. Each number uses the median of three fresh process medians with five synchronized forwards after one warmup. Rendering includes parameter checks, projection, sorting, compositing and visibility. The previous local build, mpsify and TorchDevice stopped at the missing rasterizer module. No speed ratios are available. [Trials, memory samples and import checks](evidence/round42/results.json).

The separate device probe in the same report tested 65,536 values. Both transfer flags gave identical data after synchronization, including exact addition and multiplication. MPS square differed from CPU by up to 1.20e-7 relative with either flag. Requesting pinned storage returned unpinned storage. There is no evidence of transfer overlap.

## SDXL Turbo

The [full Diffusers pipeline](validation/round43/README.md) ran at 512×512, one step, no classifier-free guidance, seed 108. FP16 inputs and both text encoders, the denoiser, the upcast FP32 decoder and the image output were checked on MPS. Three fresh processes per runtime each ran a warmup and three synchronized generations. Times cover text encoding through decoded tensor output. Model loading, placement and image file encoding are excluded.

| Runtime | Three resident medians in ms | Median | Agreement with native MPS |
| --- | --- | ---: | --- |
| Native MPS | 1047.61, 1044.95, 1044.71 | 1044.95 ms | Reference |
| MetalPort source | 1050.11, 1045.20, 1046.14 | 1046.14 ms | Exact |
| MetalPort dynamic | 1044.25, 1044.70, 1047.90 | 1044.70 ms | Exact |
| mpsify | 1046.35, 1044.54, 1046.94 | 1046.35 ms | Exact |
| TorchDevice | Scheduler noise allocation failed with the CPU generator | — | No output |

The spread is below 0.14%. Native and MetalPort trials were interleaved. A harness import collision required rerunning the competitor trials afterward. The small differences do not establish a speed lead. The median source placement took 1.29 s and the first forward took 1.26 s. The live MPS tensor sample after generation was 6.47 GiB, excluding peak workspace. Default CPU fallback was disabled.

Both placements matched the native MPS image tensor exactly. Relative to an FP32 CPU run from the same FP16 checkpoint, the MPS output measured 46.47 dB PSNR with 0.00203 mean absolute error. Both images showed a lighthouse on a lake and omitted the requested sailboat. This is an execution and equivalence test on a single prompt. It does not establish general prompt fidelity or compatibility with full SDXL base and refiner models.

A separate diagnostic changed the scheduler generator to MPS while holding the initial latent fixed. The native control still matched the original native output exactly. TorchDevice then ran, with 72.30 dB PSNR and 0.02163 maximum absolute difference from the native control. The diagnostic medians were 1031.42 ms native and 1052.15 ms TorchDevice. The changed generator and differing tensor exclude those results from the matched table. [Raw trials and hashes](evidence/round43/results.json).

## Partial CUDA blocks and vector padding

The earlier build flagged all three CUDA fixtures and rejected the inline extension. The new compiler accepted all four paths across six lengths in both placements. All **48 cases** matched the NumPy FP32 outputs exactly at the checked iterations. The inputs range from one value to 1,048,587 values. Both competitor imports stopped at the missing CuPy module.

| 1,048,587 elements, 64 lanes | Source control | Source translated | Dynamic control | Dynamic translated |
| --- | ---: | ---: | ---: | ---: |
| Reverse with negative padding | 0.267 ms | 0.237 ms | 0.279 ms | 0.243 ms |
| Conditional activation | 0.560 ms | 0.261 ms | 0.560 ms | 0.250 ms |
| Adjacent squared difference | 0.391 ms | 0.245 ms | 0.396 ms | 0.257 ms |
| Same difference, inline extension | 0.413 ms | 0.257 ms | 0.407 ms | 0.238 ms |

Resident medians of eight alternating synchronized trials in one process per mode. The native PyTorch control allocates its results. RawKernel reuses a destination. The extension includes allocation. These are operator timings. They do not establish a whole-model speedup or equivalence to NVIDIA CUDA.

The first native MPS control failed for long vectors. A separate test isolated incorrect constant padding on this PyTorch 2.9.1 M5 setup. The timings above use verified concatenation instead. On 1,051,008 pretrained MiniLM feature values, the old masked Triton maximum disagreed with the CPU reduction in 3 of 1,027 groups. Both new placements matched all groups on all nine calls. Median source and dynamic times were 0.287 and 0.312 ms versus 0.244 and 0.253 ms for native concatenation plus reduction. This reduction was applied after MiniLM inference. [Reproduction and limits](validation/round44/README.md) and [all samples](evidence/round44/results.json).

## Rectangular CUDA launches

Both placements passed all **56 cases** across four CUDA expressions and seven shapes, including single-axis tails, odd blocks and both axes partially filled. The maximum absolute difference from NumPy was 4.77e-7. The earlier MetalPort build flagged all four kernels for review. mpsify and TorchDevice stopped at the missing CuPy import, so neither has a comparable time.

| FP32 operation on 721 × 1,281 | Source native MPS | Source translated | Dynamic native MPS | Dynamic translated |
| --- | ---: | ---: | ---: | ---: |
| Scaled sum and conditional activation | 0.453 ms | 0.283 ms | 0.497 ms | 0.278 ms |
| Transpose | 0.262 ms | 0.238 ms | 0.253 ms | 0.225 ms |
| Column bias and row gain | 0.425 ms | 0.241 ms | 0.424 ms | 0.217 ms |
| Transposed read and subtraction | 0.324 ms | 0.268 ms | 0.312 ms | 0.248 ms |

Both paths reused the destination. Native compound expressions may allocate intermediate tensors. Times are medians of eight synchronized alternating samples per path in one process per placement. Speed varied with size. For example, the 1×1 source bias and gain took 0.192 ms translated versus 0.188 ms native.

A fifth kernel combined bias addition and transposition on pretrained query projections from MiniLM (383×384) and FastWan (1,027×1,536). Both matched the CPU results exactly for these seeded inputs. The FastWan operator took 0.249 ms versus 0.391 ms for a single native transposed addition in source placement and 0.261 versus 0.401 ms in dynamic placement. MiniLM took 0.379 versus 0.445 ms and 0.373 versus 0.445 ms respectively. These measurements exclude the projection itself. They establish operator transfer only. No end-to-end generation or CUDA hardware comparison was performed. [Reproduction and methodology](validation/round45/README.md) and [raw measurements](evidence/round45/results.json).

## CUDA block reductions

The M5 matched an independent NumPy FP32 reduction tree in **54 of 54 cases** across source and dynamic placement with implicit MPS fallback disabled. The largest absolute difference from an FP64 reduction of the staged FP32 values was 2.13e-5 or less. The prior runtime flagged every fixture for review. Both mpsify and TorchDevice stopped at the CuPy import, so no competitor timings are available.

| FP32 operation | Source native MPS | Source translated | Dynamic native MPS | Dynamic translated |
| --- | ---: | ---: | ---: | ---: |
| Sum, 256 lanes | 0.246 ms | 0.240 ms | 0.252 ms | 0.227 ms |
| Dot product, 128 lanes | 0.305 ms | 0.249 ms | 0.312 ms | 0.233 ms |
| Maximum, 64 lanes | 0.258 ms | 0.228 ms | 0.257 ms | 0.229 ms |
| Minimum, 64 lanes | 0.256 ms | 0.240 ms | 0.252 ms | 0.213 ms |
| Sum of squares, 128 lanes | 0.227 ms | 0.244 ms | 0.238 ms | 0.213 ms |

Each result covers one block. The first four rows process 1,048,587 resident values with a short final block. The last uses 1,048,576 values in full blocks. These are medians of eight synchronized alternating trials per path after a separate first call. Native PyTorch MPS uses explicit tail concatenation and separate products where needed. Translation combines these steps. Both paths reuse the output. Small differences in a single process per placement may reflect timing noise.

**Native RMS normalization stayed faster in all eight layer checks.** A sixth kernel supplied partial sums of squares for a PyTorch normalization step on pretrained FastWan query features and Qwen embeddings. Relative L2 error versus CPU FP64 stayed below 7.3e-8 for the combined path. At 1,027 rows, FastWan took 1.890 ms translated versus 0.398 ms native in source mode and 0.751 versus 0.270 ms in dynamic mode. Qwen took 0.479 versus 0.254 ms and 0.496 versus 0.250 ms respectively. Native RMS normalization remains the default. These tests cover individual operations and exclude projection and model startup. [Method and reproduction](validation/round46/README.md) and [measurements](evidence/round46/results.json).

## Compact CUDA extension outputs

The previous build rejected all three wrappers. Both inference placements now allocate one FP32 result per block in an inline sum, inline dot product and file-based sum of squares. All 30 shape and placement cases matched the NumPy FP32 tree exactly. The last kernel requires full blocks.

| Operation | Source native MPS | Source translated | Dynamic native MPS | Dynamic translated |
| --- | ---: | ---: | ---: | ---: |
| Sum | 0.342 ms | 0.422 ms | 0.260 ms | 0.230 ms |
| Dot product | 0.317 ms | 0.258 ms | 0.310 ms | 0.245 ms |
| Sum of squares | 0.234 ms | 0.208 ms | 0.427 ms | 0.508 ms |

M5 medians of eight synchronized alternating samples, with output allocation included. The first two rows use 1,048,587 values. The last uses 1,048,576. Each process measures setup and first calls separately. The mixed results give no general speed advantage. [Fixtures](validation/round47/fixtures.py) and [samples](evidence/round47/results.json).

## ComfyUI video interpolation

Two unchanged [ComfyUI Frame Interpolation](https://github.com/Fannovel16/ComfyUI-Frame-Interpolation/tree/1dc610da0a3785753c8746eea1ffda77db1b2665) nodes ran with pretrained weights and the real ComfyUI device manager. Two photographs at 256 × 144 produced three frames. Both endpoints were preserved. Only the generated frame counts toward the error metrics.

| Model and timing | CPU | Assisted MPS | MetalPort source | MetalPort dynamic |
| --- | ---: | ---: | ---: | ---: |
| IFRNet-S resident forward | 10.39 ms | 6.06 ms | 5.78 ms | 6.25 ms |
| IFRNet-S complete node | 46.75 ms | 73.56 ms | 71.30 ms | 73.45 ms |
| AMT-S resident forward | 41.88 ms | 14.07 ms | 13.71 ms | 15.43 ms |
| AMT-S complete node | 85.26 ms | 104.61 ms | 106.12 ms | 116.07 ms |

**CPU was fastest for complete node calls at this size.** Resident M5 inference was faster than CPU for both models. The original nodes rebuild the model and reload weights on each invocation. Keeping eligible checkpoint copies on CPU until the model moves to MPS reduced AMT-S's complete node median from 182.29 to 106.12 ms in source mode and from 182.31 to 116.07 ms in dynamic mode. Five synchronized forward samples and three complete calls per placement, excluding a separate initial call.

The previous runtime produced AMT-S root mean square error of 0.0441 versus CPU. The new Metal sampler reduced that to 1.29e-7. The maximum absolute difference on a 0–1 scale was 3.10e-6 for AMT-S and 8.23e-6 for IFRNet-S in both modes. This checks numerical fidelity to the upstream calls. The upstream IFRNet node passes timestep and scale in a different order than its model signature. Timing and error results preserve that behavior.

Unassisted PyTorch MPS, mpsify and TorchDevice stopped on IFRNet-S border sampling and failed AMT-S CUDA checkpoint placement. No comparable timings were available. The assisted MPS control explicitly remapped checkpoint storage, made both sampling inputs contiguous and clamped border coordinates. All modes used the same temporary legacy OrderedDict alias for the verified AMT checkpoint. The model results cover direct node calls only. [Method, limitations and reproduction](validation/round47/README.md) and [evidence](evidence/round47/results.json).

## Shared CUDA transpose tiles

All **42 cases** matched NumPy exactly in both placements, including shapes smaller than the block and partial tiles on both axes. The prior runtime flagged all three kernels for review. Both competitor tools stopped at the missing CuPy import. The compiler proves the shared copy redundant and emits a direct transposed store.

| FP32, 721 × 1,281 | Source native MPS | Source translated | Dynamic native MPS | Dynamic translated |
| --- | ---: | ---: | ---: | ---: |
| Transpose | 0.304 ms | 0.256 ms | 0.263 ms | 0.210 ms |
| Bias and transpose | 0.315 ms | 0.235 ms | 0.318 ms | 0.228 ms |
| Subtract and transpose | 0.368 ms | 0.260 ms | 0.364 ms | 0.247 ms |

The M5 used resident buffers and eight alternating synchronized samples per path after separate first calls. A fourth kernel matched CPU bias addition and transposition exactly on seeded MiniLM and FastWan query projections. The FastWan operation took 0.261 versus 0.392 ms native in source mode and 0.252 versus 0.394 ms native in dynamic mode. This excludes projection, startup and the rest of the video pipeline. [Reproduction](validation/round48/README.md) and [evidence](evidence/round48/results.json).

## Triton row arithmetic

MetalPort ran the unchanged squared ReLU operator file from [Liger Kernel](https://github.com/linkedin/Liger-Kernel/tree/b7d2917956cfdd0a5a047c472506cecc9f61b86b), including both its forward and explicit backward launch wrappers. The test isolated three upstream helpers from other package initialization. **All 72 cases matched CPU FP64 rounded to the output precision exactly.** The previous runtime flagged the module for review. mpsify and TorchDevice stopped at the Triton import.

| 128 × 8,192 | Source native MPS | Source fused | Dynamic native MPS | Dynamic fused |
| --- | ---: | ---: | ---: | ---: |
| FP32 forward | 0.235 ms | 0.221 ms | 0.241 ms | 0.212 ms |
| FP32 backward | 0.380 ms | 0.263 ms | 0.963 ms | 0.389 ms |
| FP16 forward | 0.227 ms | 0.247 ms | 0.427 ms | 0.512 ms |
| FP16 backward | 0.322 ms | 0.238 ms | 0.352 ms | 0.273 ms |
| BF16 forward | 0.215 ms | 0.216 ms | 0.211 ms | 0.229 ms |
| BF16 backward | 0.352 ms | 0.258 ms | 0.311 ms | 0.244 ms |

The fused path had lower medians in 45 of 72 comparisons with native MPS and 59 of 72 comparisons with the initial unfused MetalPort implementation. At the largest size the backward calls benefited in both placements, while FP16 and BF16 forward calls took longer. Times include allocating an output. Each median uses eight synchronized samples after a separate first call. Native MPS alternates with the tested implementation in the same process. The unfused implementation runs in a separate process. The dynamic FP32 backward timing was particularly variable. These operator tests do not establish whole-model acceleration, general training support or equivalence to NVIDIA Triton. [Method](validation/round49/README.md) and [all timings](evidence/round49/results.json).

## Tiled Triton SwiGLU

MetalPort now accepts four previously rejected [Liger kernels](validation/round50/README.md). All 96 cases matched native MPS exactly across two placements, two grid layouts, three dtypes, four shapes and forward or explicit backward execution. Both in-place backward outputs were checked. Maximum relative L2 error against the CPU reference was 3.21e-5. Both competing tools stopped at the Triton import.

| FP32, 32 × 8,193 with 256-column tiles | Source native | Source MetalPort | Dynamic native | Dynamic MetalPort |
| --- | ---: | ---: | ---: | ---: |
| Forward | 0.245 ms | 0.248 ms | 0.235 ms | 0.264 ms |
| Backward | 0.330 ms | 0.354 ms | 0.338 ms | 0.393 ms |

The translated path uses resident PyTorch operations. It was slower in every wide tiled case on this run. The medians cover eight alternating synchronized samples per path. Startup, input reset and accuracy checks are excluded. [Full measurements](evidence/round50/results.json).

### FlashInfer single-request attention

[Sixty M5 comparisons](evidence/round52/results.json) exercised the [single-request adapter](COMPATIBILITY.md#single-request-flashinfer-attention). Maximum relative L2 error against CPU FP64 was 1.45e-6 in FP32, 5.42e-4 in FP16 and 1.68e-3 in BF16. Warm medians ranged from 0.259 to 1.883 ms over five shapes, both KV layouts and both placements. Neither mpsify nor TorchDevice could import flashinfer in this environment. There is no competitor timing for that API.

The [Transformers test callback](validation/round52/README.md) used prefill and cached decode in each of 24 Qwen2.5 0.5B layers. Eight greedy tokens matched SDPA exactly. Relative L2 over all eight full logit vectors was 5.82e-7 or less. Timings include model execution and cache updates, separate from model load and the first run.

| Placement | Native SDPA median | FlashInfer adapter median | Added time |
| --- | ---: | ---: | ---: |
| Source | 134.00 ms | 139.77 ms | 4.3% |
| Dynamic | 134.53 ms | 141.07 ms | 4.9% |

Each median uses four warmed, synchronized trials. The SDPA control ran inside the same placement context. This compares PyTorch paths on one M5. An unchanged FlashInfer application, CUDA kernel timing and paged serving remain untested.

### Wan 2.2 TI2V 5B text inference

The [reproduction](validation/round51/README.md) uses the upstream Diffusers transformer, VAE and UniPC scheduler with the separately streamed FP16 UMT5-XXL encoder. The [M5 data](evidence/round51/results.json) cover the text path with BF16 denoising and FP32 decoding, using the same seed, prompt embeddings and input dimensions. Prompt encoding took 2.28 seconds once. Loading, placement, encoding the MP4 and transferring output to the host are outside generation timing.

| Placement | Load (s) | Place (s) | First (s) | Warm median (s) | Final frames vs native |
| --- | ---: | ---: | ---: | ---: | --- |
| Native MPS | 16.94 | 6.81 | 10.73 | 7.841 | Reference |
| Source | 14.58 | 4.97 | 9.51 | 7.829 | Identical |
| Dynamic | 14.38 | 5.91 | 9.94 | 7.825 | Identical |
| mpsify | 14.15 | 3.83 | 9.25 | 7.817 | Identical |
| TorchDevice | 14.19 | 4.16 | 8.99 | 7.836 | Mean absolute difference 0.121 |

Nine frames at 256 × 160, four steps, guidance 1, one first invocation and three synchronized repeats. The entire spread in medians was under 0.4%. No speed advantage can be established. TorchDevice's difference is unexplained. Sampled live MPS allocations were about 12.9 GB after generation. These samples exclude transient peaks. Diffusers 0.35.2 ignores the VAE clip_output setting. The output comparison uses the resulting bounded, postprocessed frames.

| Single guided trial | Steps | Guidance | Seconds | Visual inspection |
| --- | ---: | ---: | ---: | --- |
| Source 320 × 192, 17 frames | 20 | 5 | 40.53 | Severe color artifacts, no recognizable subject |
| Source 640 × 384, 17 frames | 25 | 5 | 167.59 | Recognizable sail and mountains, soft image with a visible grid |
| Dynamic 960 × 544, 9 frames | 28 | 3.5 | 233.55 | Clearer boat, persistent color clipping and grid artifacts |

The guided trials changed several settings and cannot isolate a cause. A separate seeded FP32 VAE decode agreed with CPU to 1.85e-6 relative L2. That control checks arithmetic on one input only. No guided quality parity or 720p readiness is claimed.

### Multi-file CUDA extension timing

The [four-file extension](validation/round53/README.md) previously failed to load. Both modes now run the three functions in sequence using Metal. All 12 input sizes and placements produced exact FP32 block sums against CPU and native MPS on bounded binary fractions. [Raw medians and trials](evidence/round53/results.json) include separate setup and first calls.

| Elements | Source native → generated | Dynamic native → generated |
| ---: | ---: | ---: |
| 257 | 0.349 → 0.322 ms | 0.212 → 0.233 ms |
| 65,539 | 0.442 → 0.358 ms | 0.234 → 0.242 ms |
| 1,048,576 | 0.553 → 0.338 ms | 0.569 → 0.398 ms |

Eight warmed synchronized calls per path. The largest input was 1.64× and 1.43× faster respectively. Some smaller dynamic cases regressed. Competitor preflight found the original PyTorch loader and no CUDA toolkit in both environments. No competitor CUDA build or timing was attempted.

### FastVideo FlashInfer on FastWan

The unchanged [FastVideo single-request backend](https://github.com/hao-ai-lab/FastVideo/blob/4c41c999980f4597d768342d5be3dd7dcd5d25b9/fastvideo/attention/backends/flashinfer.py) was exercised on the pretrained 1.3B dense FastWan text-to-video path. A validation hook selected it for every transformer self-attention and cross-attention layer. The previous adapter rejected 720 queries against a 512-token text context. The revised implementation permits independent lengths for noncausal, unpositioned cross-attention.

| M5 placement | Native SDPA median | FastVideo backend median | Latents and frames |
| --- | ---: | ---: | --- |
| Source | 5.855 s | 5.853 s | Identical |
| Dynamic | 5.864 s | 5.873 s | Identical |

The [three-step comparison](validation/round54/README.md) included FP16 denoising and FP32 decoding of nine 320 × 192 frames. [Results](evidence/round54/results.json) cover 720 FlashInfer calls per mode over one first and three warmed trials. The difference was below 0.2% in both modes. The backend ran from an isolated namespace with a test hook. The distributed FastVideo entry point, its cuDNN backend and its sparse gate weights were outside scope. This is independent of MLX benchmarks.

#### Wan guided failure controls

[Independent checks](evidence/round55/results.json) reproduced the 17-frame, 320 × 192 failure. With the same BF16 denoiser, native MPS returned byte-identical postprocessed frames in 39.51 s compared with 40.53 s for MetalPort source mode. Each was a single invocation. Switching source mode to an FP16 denoiser took 40.01 s and changed the pixels but left severe corruption. A separate encode and decode round trip of the nine-frame FastWan reference through the Wan 2.2 VAE gave 34.91 dB PSNR and 0.00957 mean absolute error on [0,1]. These results rule out a placement-induced difference for the failed sample. They do not identify a cause. The upstream [model card example](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) uses 121 frames at 1280 × 704, far outside the guided configurations tested here.

### Bit-packed attention masks

All [24 M5 cases](evidence/round56/results.json) matched the unpacked attention output exactly. The largest relative L2 error against independent CPU FP64 was 0.00169 or less. The 521 × 1,027 mask required 66,884 bytes packed versus 535,067 bytes as booleans. The score buffers still use FP32. At that size the FP32 source median increased from 3.218 to 3.355 ms and dynamic from 3.163 to 3.348 ms. This trades storage for unpacking work. [Reproduction](validation/round56/README.md) excludes initial mask creation.

### CUDA grid-stride indexing

[Two FP32 CUDA loops](validation/round58/README.md) ran through CuPy RawKernel imports. All 20 cases across five grid configurations and both placements matched native MPS and NumPy exactly. A launch with one CUDA thread and 65,541 logical indices is lowered to independent Metal work after checking that no iteration can observe another one. The [measurements](evidence/round58/results.json) include an offset output view with sentinel checks. Both mpsify and TorchDevice stopped at the missing CuPy import.

| 1,048,579 elements | Source native → generated | Dynamic native → generated |
| --- | ---: | ---: |
| Affine with local value | 0.369 → 0.277 ms | 0.342 → 0.263 ms |
| Conditional product | 0.398 → 0.358 ms | 0.407 → 0.366 ms |

Six alternating synchronized trials after the first invocation. Small cases were mixed. GPU timings compare paths on the M5. No CUDA run was available to check device-specific behavior.

### LTX-Video text generation

The [LTX-Video 2B transfer](validation/round57/README.md) used 17 frames at 320 × 192, eight denoising steps, guidance 3, a BF16 transformer and FP32 VAE. All five paths generated byte-identical postprocessed frame arrays. The CPU T5-XXL prompt stage took 2.329 s once after loading. It ran outside generation timing, and its process exited before video inference.

| M5 path | Model load (s) | Placement (s) | First generation (s) | Warm median (s) |
| --- | ---: | ---: | ---: | ---: |
| Native | 0.359 | 0.520 | 3.984 | 2.6810 |
| Source | 0.355 | 0.517 | 2.796 | 2.6805 |
| Dynamic | 0.359 | 0.519 | 2.783 | 2.6764 |
| mpsify | 0.358 | 0.511 | 2.791 | 2.6787 |
| TorchDevice | 0.358 | 0.547 | 2.791 | 2.6800 |

[Three synchronized warm trials per process](evidence/round57/results.json) show less than 0.2% spread between medians. This is a timing tie. Native ran first and may have incurred additional one-time setup. The post-call live allocation was about 5.56 GB. This excludes transient peaks. The unchanged Diffusers pipeline receives text embeddings, masks and latents prepared by the harness. Video encoding and final host copies are excluded.

A separate 25-frame source-mode sample at 512 × 320 and 30 steps took 24.811 s for generation. The one-second, 25 fps MP4 shows a red boat with a white sail crossing a mountain lake. That single run has no matched competitor timing.

### Qwen across two local processes

[The layer test](validation/round59/README.md) split the first pretrained Qwen2.5 0.5B Instruct MLP into two 2,432-feature slices. A CPU worker and an MPS worker exchanged activations through Gloo over loopback. Relative L2 against local full-precision controls was at most 1.31e-6 across 1, 17 and 128 rows. All ranks rejected missing or mismatched weights, invalid input providers, a failed calculation and inconsistent collective phases. A disconnected worker produced a timeout after 6.01 s with a six-second group timeout.

| Eight cached generation positions | All layers on MPS | One MLP split across CPU and MPS |
| --- | ---: | ---: |
| Source | 132.46 ms | 155.45 ms |
| Dynamic | 132.88 ms | 155.95 ms |

[Three warmed trials per path](evidence/round59/results.json) preserved all eight token IDs. The maximum relative L2 error over logits was 7.40e-7 or less. The split cost about 17% on this workload. Keep the MPS path for speed. The test retains the original full model for control, so it does not demonstrate reduced whole-model memory use. These are measurements on one Mac and do not predict a cluster speedup.

### FLUX.2 Klein 4B

[Distilled text-to-image generation](validation/round60/README.md) used four steps, guidance 1, a BF16 transformer and BF16 decoder. All five 384 × 384 outputs matched byte for byte before PNG encoding. Each process reused the same prompt embedding and latent seed. The explicit CPU Qwen3 step took 29.20 s after 0.19 s of setup. This cost matters for a new prompt and is excluded from every generation measurement.

| M5 path | Placement (s) | First generation (s) | Warm median (s) |
| --- | ---: | ---: | ---: |
| Native | 1.547 | 6.843 | 4.0534 |
| Source | 1.151 | 4.209 | 4.0557 |
| Dynamic | 1.103 | 4.249 | 4.0594 |
| mpsify | 0.964 | 4.202 | 4.0555 |
| TorchDevice | 1.018 | 4.262 | 4.0595 |

The [three warm trials](evidence/round60/results.json) per process showed less than 0.2% spread between medians. Native ran first and its first call may include additional setup. Post-generation live MPS allocations were about 7.93 GB, excluding peak usage. The initial host load outside placement took 0.024–0.027 s with local, memory-mapped weights after verification. These numbers do not represent disk-cold startup.

The separate 768 × 576 source run produced a recognizable red sailboat and lake scene in 10.739 s. This is one generation with the prompt already encoded.

### DeepSeek-V3 pretrained expert routing

One synthetic 7,168-element vector passed through the original layer 3 mixture-of-experts forward using the [pinned DeepSeek-V3 checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V3/tree/e815299b0bcbac849fa540c768ef21845365c9eb). The router picked eight experts from 256. We loaded all eight and the shared MLP, leaving the other 248 experts on the meta device without storage. Both modes matched the independent CPU routing order. The final relative L2 error was 2.13 × 10⁻⁷ for the split computation and 2.66 × 10⁻⁷ for the MPS control. The reference decoded the FP8 matrices with FP32 block multipliers and evaluated the selected projections on CPU.

| Forward on M5 | Source MPS | Source MPS + CPU | Dynamic MPS | Dynamic MPS + CPU |
|---|---:|---:|---:|---:|
| All active branches, one vector | 19.78 ms | 27.97 ms | 26.41 ms | 28.80 ms |
| Shared MLP alone, 256 vectors | 6.97 ms | 15.20 ms | 8.45 ms | 15.83 ms |
| Expert 0 alone, 13 vectors | 2.06 ms | 3.89 ms | 2.01 ms | 4.20 ms |

**Keep one-device execution for speed on this Mac.** Splitting each projection adds CPU work, host transfers and nine Gloo reductions per routed forward. The split path was slower in every pair. The single-device control runs the original upstream modules with full FP32 weights inside each MetalPort context. Both paths use FP32 compute after loading. The two-rank load took 0.61 s as measured on rank zero, including rank agreement and decoding. Timing excludes download, file preparation, process startup, loading and the first forward. Each cell is a median of five synchronized forwards with alternating execution order. These short runs show variability and cannot establish a general difference between placement modes.

The separate 256-vector test matched 2,048 routing decisions. It evaluated only two branches. Their combined relative L2 error was 7.05 × 10⁻⁷ or lower. Both mpsify and TorchDevice stopped at the original Triton import, so neither has a matched latency. No transformer block, token generation, arbitrary routing, second GPU or full checkpoint was tested here. See the [reproduction steps](validation/round61/README.md) and [raw samples and counters](evidence/round61/results.json).

### DeepSeek-V3 pretrained transformer block

[Layer 3](validation/round62/README.md) passed at full width for three synthetic positions with real checkpoint weights. The original block ran the attention, residuals, normalization, router, shared MLP and 22 selected experts. Both modes agreed with the CPU reference on all 24 routing decisions. A two-position prefill followed by one cached step matched a full causal pass with zero measured relative L2 difference on MPS. Relative L2 error against the independent CPU block calculation stayed below 1 × 10⁻⁷ for the final outputs and 2.4 × 10⁻⁶ for the intermediates. The previous generic loader dropped scaling metadata on a raw FP8 projection and refused to initialize the nonpersistent attention cache.

| Execution | Absorbed prefill / decode | Expanded prefill / decode | Absorbed load |
|---|---:|---:|---:|
| CPU, four threads | 62.43 / 31.80 ms | 61.65 / 31.64 ms | 1.05 s |
| MPS with host-decoded weights | 42.40 / 25.58 ms | 42.32 / 25.59 ms | 1.36 s |
| MetalPort source | 42.36 / 25.51 ms | 42.37 / 25.72 ms | 1.94 s |
| MetalPort dynamic | 42.78 / 25.84 ms | 42.40 / 25.84 ms | 1.85 s |

The absorbed layout used **71.1× less cache storage** at 4,097 allocated positions, 9,439,488 versus 671,252,480 bytes. These counts cover only the cache tensors. The two layouts took similar time for this short sequence. The MPS control uses MetalPort for import and ordinary host decoding, then runs the same FP32 torch operations. It avoids the scaled loader's extra validation. Cold loading with the scaled loader was slower. Timings are synchronized medians of five calls after a separate first call, excluding load, CPU reference and checkpoint preparation. The [earlier import controls](validation/round61/README.md) for this same upstream source stopped at Triton.

The caller selects the checkpoint ranges with a CPU routing calculation. No weights were loaded for the other 234 routed experts. The test covers a single real block for a fixed trajectory. It cannot measure whole-model tokens per second or validate text quality. See the [measurements](evidence/round62/results.json).

### Launch-sized CUDA shared memory

In two placements, [132 paired cases](validation/round63/README.md) matched NumPy exactly on the M5. The original compiler rejected all four dynamic kernels and both wrappers. The new path checked the byte count and reused a width-specific Metal shader. Each timing below is a synchronized warm median of five trials over 1,048,583 FP32 elements with resident inputs. Times include output handling. The RawKernel tests deliberately use an offset output with canaries.

| Source mode | Native MPS | Translated |
|---|---:|---:|
| Sum per 256 threads | 0.256 ms | 0.236 ms |
| Dot product per 256 threads | 0.323 ms | 0.234 ms |
| Reverse each 256-element tile | 0.319 ms | 0.283 ms |
| Squared neighbor difference, 64-thread wrapper | 0.607 ms | 0.246 ms |

The native sequence uses concatenation when padding is necessary. [The separate control](validation/round63/singleton.py) reproduced PyTorch 2.9.1 MPS corruption on long 1D constant padding even at zero pad width. Reversal alone was correct. Neither pinned competitor imported CuPy here.

Eight held-out normalization comparisons on Qwen and FastWan features matched a CPU FP64 formula within 7.3 × 10⁻⁸ relative L2. Keep native RMS normalization enabled. At 1,027 rows in source mode the composed reduction took 2.56 ms versus 0.71 ms for FastWan and 1.30 ms versus 0.41 ms for Qwen. These are operator measurements. NVIDIA hardware equivalence remains open. [Samples and rejection evidence](evidence/round63/results.json)

### Packed Triton projections

[Two original Liger Kernel definitions](https://github.com/linkedin/Liger-Kernel/blob/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/swiglu.py) passed forward, backward and in-place backward checks over four shapes and three dtypes in both modes. The previous planner left them for review. All 72 fused cases and the paired staged runs stayed within 0.000020 relative L2 of a rounded FP64 formula. Both comparison adapters stopped at the Triton import.

| 257 rows × 4,096 FP16 output channels, source mode | PyTorch MPS | Staged MetalPort | Fused MetalPort |
|---|---:|---:|---:|
| Forward | 0.397 ms | 0.596 ms | 0.245 ms |
| Backward | 1.002 ms | 1.099 ms | 0.258 ms |
| In-place backward | 0.959 ms | 1.081 ms | 0.272 ms |

Each operator median covers eight synchronized warm samples after a separate first call. Staged measurements came from a separate process. The native column uses the control paired with the fused implementation. The backward kernels are explicitly invoked formulas, without a training run.

**Qwen generation was effectively unchanged.** The caller combined gate and up projections across all 24 pretrained layers and called Liger's original packed launch. All variants emitted the same eight greedy tokens. The maximum logit relative L2 error was 6.71 × 10⁻⁷. Median time in milliseconds over six warm generations, including prompt processing and the KV cache, was as follows.

| Placement | Original | Combined projections with PyTorch | Combined projections with Liger on Metal |
|---|---:|---:|---:|
| Source | 133.14 | 133.20 | 133.62 |
| Dynamic | 133.90 | 133.93 | 134.22 |

Model loading and weight concatenation are measured separately. The control and candidate both run inside a MetalPort context. Activation fusion made a difference on the larger operator inputs. The short generation test provides no reason to repack Qwen by default. [Reproduction](validation/round64/README.md) · [Raw measurements](evidence/round64/results.json)

### Wan scheduler and guidance controls

The Wan 2.2 TI2V 5B sailboat trajectory still failed at 320 × 192, 17 frames and 20 steps. We varied the UniPC flow shift and classifier-free guidance while retaining the prompt, encoder outputs, CPU noise, BF16 denoiser and FP32 decoder. All four settings produced severe color corruption and grid artifacts at frames 0, 8 and 16. Decreasing clipping did not restore a recognizable scene.

| Flow shift | Guidance | Clipped channel samples | Final latent SD | Placement |
|---:|---:|---:|---:|---|
| 5 | 5 | 27.9% | 3.71 | Dynamic |
| 2 | 5 | 31.0% | 4.64 | Source |
| 5 | 2 | 20.7% | 3.33 | Source |
| 2 | 2 | 25.3% | 3.86 | Both |

The first row exactly reproduced the prior native and source frame files. The last row was byte-identical between placements. These checks rule out the two tested single-parameter changes and their combination as sufficient fixes for this input. No default changed. These runs include instrumentation and serve as quality diagnostics. [Method](validation/round65/README.md) · [Stepwise latent and frame statistics](evidence/round65/results.json)

### Paged cache and short-query attention

The [three pinned vLLM wrappers](validation/round66/README.md) ran in both modes. All 36 cache cases preserved the exact key and value layout, skipped padded rows and respected nonsequential page IDs. The maximum paged attention relative L2 error against a CPU FP64 formula was 0.00276 or less across FP32, FP16 and BF16. The original runtime, mpsify and TorchDevice lacked all three registered operators. These probes use extracted Python functions. They do not run the vLLM engine.

Direct Metal attention beat the staged paged implementation in all 36 pairs. The median per-case speedup was **1.72× in source and 1.74× in dynamic mode**. For the 1,027-position FP16 case without ALiBi, source mode took 0.803 ms versus 0.968 ms staged. Dense PyTorch MPS took 0.480 ms with already expanded keys and values. The dense control avoids page validation, address translation and KV gathering. It uses explicit matrix products and softmax after a three-dimensional native SDPA attempt crashed. The cause of that crash remains unconfirmed.

| Pretrained Qwen, eight tokens | Unmodified attention | Staged pages | Direct Metal pages |
|---|---:|---:|---:|
| Source | 132.75 ms | 174.19 ms | 149.89 ms |
| Dynamic | 133.31 ms | 172.56 ms | 153.37 ms |

One layer used the original vLLM wrappers to write keys and values and decode seven positions after prefill. All runs returned the same eight greedy tokens and logit error stayed below 2.5 × 10⁻⁷. The test preserves the Transformers cache as well. It includes host validation and duplicate cache maintenance. Native timings come from the run paired with direct Metal. These results favor keeping the original path for this short request.

**A separate attention correctness issue** appeared when testing the dense control. On this M5 with PyTorch 2.9.1, an isolated native four-dimensional single-query test at 1,027 cached positions reached relative L2 error 2.62 after interleaved allocations. Repeating the matched workload with an all-valid mask reduced the worst error to 0.00395 in both modes. Other allocation sequences did not reproduce the severe failure. On the 60-case grouped sweep the worst error rose from 0.00243 native to 0.00524 guarded. The mask trades some low-precision accuracy on otherwise successful cases for protection against the observed large discrepancy. [Raw comparisons](evidence/round66/results.json)

### Default queue lifetimes

The [queue caller](validation/round67/measure.py) submitted matrix multiplication, recorded a dependency event, released references and submitted more work before synchronization. In 53 of 54 calls the event was still pending at the second query. Every event completed after synchronization. Both placements agreed with the CPU FP64 calculation within 9.4 × 10⁻⁷ relative L2. At width 512 the source median increased from 0.214 ms to 0.415 ms with the explicit event, wait and retention calls. Each configuration had eight warm trials after the first run. The same caller failed with mpsify and TorchDevice before completion, so no timing ratio is available.

A separate test used the original [Diffusers 0.37.1 transfer method](https://github.com/huggingface/diffusers/blob/v0.37.1/src/diffusers/hooks/group_offloading.py) on pretrained FastWan and Qwen query projections. All eight transfer cases produced bit-identical outputs to direct MPS transfers. The table shows source-mode medians for copying the weight and bias, evaluating 33 rows and synchronizing, in milliseconds over six warm trials.

| Projection | Blocking direct / helper | Nonblocking direct / helper |
|---|---:|---:|
| FastWan | 1.546 / 1.327 | 0.394 / 0.398 |
| Qwen | 1.185 / 1.191 | 0.198 / 0.201 |

The nonblocking flag lowered elapsed time in this sequence. Every trial synchronized before reading its result. These measurements cannot establish overlap or pinned-memory support. [Reproduction](validation/round67/README.md) · [Evidence](evidence/round67/results.json)

### DeepSeek-V3 and R1 expert residency

For all 61 layers, see the separate [V3 generation results](benchmarks/field/STREAMING.md) and [R1 generation benchmark](benchmarks/field/R1.md). The timings below cover a single layer.

On the 32 GB M5, an eight-entry [expert cache](COMPATIBILITY.md#demand-loading-for-routed-experts) reduced the live MPS allocation increase for each tested layer from **4.49 to 2.23 GiB**. Both placements returned bit-identical outputs to the eager control. Loading new routes was expensive. The first decode after prefill took **416–454 ms**, compared with about **26 ms** when the control already had all participating experts.

Each checkpoint ran the unchanged upstream layer 3 forward path on three synthetic hidden states, with two positions of prefill and one cached decode. Both runs used the original absorbed MLA implementation, shared branch and full-width routed experts. FP8 weights were decoded into FP32. The eager control used host scale expansion and a list of the 22 active experts from the preceding run. The bounded path took its requests directly from the router, with no such list supplied to the loader. Its reader had only verified local slices. A request for an absent expert failed explicitly.

| Checkpoint and placement | Setup ms | Prefill ms | First decode ms | Repeated decode ms | Eager repeated ms |
|---|---:|---:|---:|---:|---:|
| DeepSeek-V3 source | 427 | 1,017 | 454 | 25.72 | 25.86 |
| DeepSeek-V3 dynamic | 441 | 1,016 | 449 | 25.82 | 26.02 |
| DeepSeek-R1 source | 283 | 962 | 416 | 25.82 | 25.77 |
| DeepSeek-R1 dynamic | 289 | 965 | 421 | 25.97 | 25.89 |

Setup includes block construction after reading shared metadata and preparing inputs. On-demand misses include local file reads, digest checks, conversion and placement. Each block incurred 23 loads and 15 evictions through the first decode. The eager setup alone took 1,102–1,157 ms. Repeated times are synchronized medians of nine replays of the same final position, all cache hits. Generating fresh tokens may change the routes. These figures cannot predict generation throughput. Both checkpoints matched all 24 CPU routing choices per placement. Relative L2 output error was below 9e-8, with unchanged earlier cache entries.

The live memory measurement subtracts the MPS allocation before setup from the synchronized allocation after the initial decode. It excludes later repeats and does not measure peak memory or process RSS. Routed FP32 parameter storage alone fell from 3.61 to 1.31 GiB. The bank limits resident modules, with additional memory needed for allocation and execution.

A separate one-position R1 MoE test had eight active routed experts and one shared branch. Repeated medians were **19.54 ms source, 19.64 ms dynamic and 19.28 ms direct PyTorch MPS**. All eight fit, so resident storage was unchanged. The direct control implemented the same route selection and expert arithmetic outside MetalPort. Both pinned mpsify and TorchDevice checks stopped at the upstream Triton import. No competitor latency was available.

This verifies checkpoint slices and a single layer per model. Arbitrary prompts, the complete 61-layer checkpoints and end-to-end generation remain open. [Reproduction](validation/round68/README.md) · [Evidence](evidence/round68/results.json)

### Three-axis CUDA launches

The [packed layout compiler](COMPATIBILITY.md#three-axis-cuda-launch-geometry) produced exact NumPy results on **90 of 90** paired M5 cases with implicit MPS fallback disabled. Three kernels each ran on five shapes and three block geometries in both placements. Translation had a lower warm median than direct PyTorch MPS in 38 of 45 source cases and 43 of 45 dynamic cases. The table shows the largest shape, 513 × 41 × 49. Each entry gives the median of the three block-specific medians in milliseconds. Each block had nine synchronized warm trials with alternating order.

| Operation | Source direct / translated | Dynamic direct / translated |
|---|---:|---:|
| Add channel bias and multiply by spatial mask | 0.452 / 0.252 | 0.451 / 0.228 |
| Permute two axes | 0.247 / 0.243 | 0.246 / 0.237 |
| Scaled broadcast, absolute value and reordering | 0.477 / 0.319 | 0.475 / 0.314 |

Fusion helped the two arithmetic cases more than the plain permutation. Both implementations wrote into provided output buffers. Startup can dominate small calls. The first source-mode bias and mask call took 55.77 ms including shader preparation. The pinned mpsify and TorchDevice runs both stopped at the CuPy import. No CUDA hardware comparison or competitor timing was possible. [Reproduction](validation/round69/README.md) · [Evidence](evidence/round69/results.json)

### Wan 2.2 fixed denoiser input

The first step of the earlier 17-frame sailboat failure was reproduced at timestep 999. In both MetalPort placements, **all ten saved tensors matched native MPS exactly**. These were three block outputs on each branch, the two predictions, the guided prediction and the next latent. The first latent's mean, standard deviation and absolute maximum also matched the earlier failed video run.

An independent CPU execution of the same pretrained transformer expanded its BF16 weights to FP32 one block at a time. The initial inputs were rounded identically. Relative L2 differences against CPU were 1.11% for the positive prediction, 1.21% for the negative prediction, 3.35% after guidance and 0.081% in the next latent. This comparison changes both device and arithmetic precision. It cannot assign the difference to either one alone.

A separate translated three-axis guidance kernel on these predictions matched direct FP32 MPS exactly. Median times for direct and translated calls were 0.378 and 0.303 ms in source mode, 0.168 and 0.179 ms in dynamic mode. The first source call cost 88.22 ms. The kernel ran separately from the BF16 pipeline. No production setting changed.

The CPU run continued through all 20 denoising and scheduling steps with FP32 arithmetic after the matched first input. It used the same saved MPS text embeddings. The resulting latent had a standard deviation of 1.70, versus 3.71 in the earlier MPS BF16 run. Both produced unusable images. [Frames 0, 8 and 16](validation/round69/review.json) of the CPU trajectory showed multicolored patches without a recognizable sailboat. Decoding that same latent on CPU and MPS yielded mean absolute pixel difference 2.85e-7 and maximum 1.13e-5 on a zero-to-one scale.

The visual failure therefore occurs even with the denoiser, scheduler and decoder on CPU. Changing the decoder device had little effect on the same latent. The shared prompt embeddings, model settings, scheduler and small spatial and temporal dimensions remain candidates. No working Wan 2.2 text-to-video result is claimed. [Reproduction](validation/round69/README.md) · [Evidence](evidence/round69/results.json)

### Pitched CUDA buffers

All 60 source and dynamic cases agreed exactly with NumPy, including untouched padding and storage outside offset outputs. The same path extracted all active UMT5 tokens from the two padded 4,096 × 512 prompt matrices. The translated kernels had lower warm medians than direct PyTorch MPS in **35 of 60** comparisons. The advantage depended on the operation and destination offset. Both pinned competitors stopped at the CuPy import.

The table gives synchronized median milliseconds over nine warm calls for 513 × 2,049 logical elements with 31 extra elements per input row on the first source. Each cell lists direct MPS then translated Metal in source placement. The caller provided the destination for both paths.

| Operation | Base output | Output offset by five floats |
|---|---:|---:|
| Scaled blend | 0.330 / 0.263 | 0.338 / 0.346 |
| Bias and transpose | 0.328 / 0.239 | 0.332 / 0.316 |
| Copy into packed rows | 0.230 / 0.239 | 0.239 / 0.267 |

The offset case includes staging and copy-back. The padded path preserves destination contents for this reason. These are MPS comparisons with the original CUDA indexing represented in Metal. [Reproduction](validation/round70/README.md) · [Evidence](evidence/round70/results.json)

### Independent Wan conditioning and larger input

An independent Transformers UMT5-XXL CPU run used the original Diffusers prompt routine, the same checkpoint and full 512-token padding. Its two embeddings differed from the streamed MPS encoder by 5.59e-6 and 5.11e-6 relative L2. There were 820 and 400 differing elements after BF16 rounding. Small differences remain possible even with matching token counts.

A combined native run at 640 × 384 was stopped when system swap usage exceeded 30 GB. No usable timing or output came from that attempt. A separate source-mode run saved the latent after 20 guided steps in 68.24 seconds. Sampled driver allocation at step boundaries stayed around 13.35 GiB. A second process used the upstream FP32 decoder in 76.77 seconds. Tiling was enabled but the latent was below the implementation’s tile threshold. These timings exclude model loading and placement. The resulting 17 frames showed a recognizable sail against mountains. Strong blur, a grid pattern and 56.69% clipped channel values failed [visual review](validation/round70/review.json). This experiment changed resolution and conditioning together. It cannot isolate one cause.

### Literal loops and dim3 wrappers

[All 32 checks](evidence/round71/results.json) matched the FP32 CPU reference exactly. The table shows synchronized warm medians in milliseconds for 1,098,931 elements. Each pair lists direct MPS followed by MetalPort. Nine repeats rotated execution order. The separately measured staged loop evaluator took 0.971 and 1.418 ms in source mode.

| Operation | Source | Dynamic |
|---|---:|---:|
| Polynomial | 0.913 / 0.261 | 0.922 / 0.272 |
| Iterative refinement | 1.280 / 0.280 | 1.271 / 0.290 |
| Two-axis combine | 0.331 / 0.290 | 0.328 / 0.264 |
| Three-axis transform | 0.379 / 0.241 | 0.372 / 0.232 |

The smaller cases include a saved Wan latent. The faster loops remove intermediate dispatches. They do not measure denoiser speed. Both mpsify and TorchDevice stopped at the Triton import in this environment. [Reproduction](validation/round71/README.md)

A separate 640 × 384, 17-frame Wan 2.2 run in dynamic mode took 137.01 s for 40 steps with shift 5 and guidance 3.5, then 76.78 s for standard decoding with the tiling flag enabled below its activation threshold. Clipping fell to 47.39% but a grid remained across the water and mountains. [Review failed](validation/round71/review.json). The changed step count and guidance preclude a placement comparison.

### Translated RMS on Qwen

Two original Unsloth 2026.12.9 forward kernels were extracted intact. In [48 paired trials](evidence/round72/results.json), 47 translated warm medians beat the direct PyTorch MPS equivalents. At 257 × 4,096 the standard source-mode FP16 path took 0.222 ms versus 0.667 ms. BF16 took 0.226 ms versus 0.635 ms. Worst relative L2 errors against a CPU float64 reference with explicit casting boundaries were 4.58e-5 for output and 9.73e-8 for the reciprocal statistic. Neither comparison package supplied the Triton import.

The [transfer harness](validation/round72/README.md) swapped all 49 RMS modules in pretrained Qwen2.5 0.5B in memory. All eight greedy IDs matched. Relative logit L2 stayed below 1.01e-6. Six warm repeats gave 133.30 ms direct and 131.21 ms translated in source mode, 133.92 and 132.61 ms in dynamic mode. That small difference cannot establish a general model speedup.

### Native Apple inference on Qwen

One prompt, the same pretrained checkpoint and eight greedy IDs. The timings exclude imports, model setup and first generation. Each median covers six subsequent synchronized requests. Compare within a row only. Different stacks use different MLX-LM revisions and cache implementations.

| Engine | Native ms | Inside source ms | Inside dynamic ms |
|---|---:|---:|---:|
| [Unsloth Python on MLX](evidence/round73/results.json) | 155.28 | 153.67 | 154.04 |
| [vLLM Metal 0.35.0](evidence/round74/results.json) | 68.34 | 68.25 | 68.26 |

[Unsloth](validation/round73/README.md) loaded 290 FP32 arrays. Direct MLX-LM took 153.33 ms. No translated calls were recorded. [vLLM Metal](validation/round74/README.md) used its own paged attention implementation. The dynamic run recorded 13 torch.device calls. Both precision controls requesting FP32 matched all eight IDs. Both automatic BF16 controls diverged at token three, regardless of generation defaults. This isolates the observed difference to the requested precision setting on this input. It does not establish a universal accuracy preference. Neither stack demonstrates a speedup from MetalPort.

### Partitioned cache decoding

The [vLLM v2 wrapper](validation/round75/README.md) passed 36 paired cases with shuffled pages, grouped query heads, FP32, FP16 and BF16, optional ALiBi and lengths from 1 to 4,099. The final output, active scratch values and untouched inactive slots were checked independently. The largest relative output L2 error for Metal was 0.00295 or less. The previous runtime, mpsify and TorchDevice lacked the operator here.

| Median of 18 warm case medians, ms | Source | Dynamic |
|---|---:|---:|
| Pre-expanded dense MPS | 0.628 | 0.576 |
| Staged paged MPS | 1.673 | 1.962 |
| Metal with separate metadata reads | 1.276 | 0.958 |
| Metal with combined metadata read | 0.722 | 0.779 |

The final kernel was faster in 33 of 36 comparisons against staged paged MPS and 11 of 36 against pre-expanded dense MPS. The latter avoids cache lookup and scratch writes. The single-partition shortcut alone had little effect on Qwen. With both changes, eight tokens took 149.06 versus 132.81 ms in source mode and 152.12 versus 134.02 ms in dynamic mode. In this one-layer substitution the short prompt still favored standard Transformers. All IDs matched and relative logit L2 was below 2.48e-7. [Evidence](evidence/round75/results.json)

### Wan first-frame guidance checks

At 640 × 384, 17 frames, 20 steps and shift 5, the initial frame had 23.34% clipped channel values for native guidance 1 and 23.40% for native guidance 2. The prior source-mode guidance 5 latent gave 33.22% on this frame. All three showed a grid and severe blur. [Review](validation/round75/review.json) covers only the initial frame. The guidance 5 comparison also changes placement.

### Default queue timing pairs

[PyTorch 2.9.1 and 2.14.0](evidence/round76/results.json) measured 96 translated pairs and returned exactly the original duration for all 480 subsequent reads. The [test](validation/round76/README.md) alternated native and translated calls, with one initial and seven warm trials per case. The 32-product workload used 1,024 × 1,024 FP32 matrices. Across both placements and versions, warm event medians were 18.52–18.56 ms native and 18.53–18.58 ms translated. The end marker synchronizes the entire default queue when explicitly synchronized through MetalPort. No concurrency speedup is implied.

### Pinned host transfers

[12 paired cases](evidence/round77/results.json) in the isolated PyTorch 2.14.0 environment round-tripped FP32, FP16 and BF16 tensors exactly, with verified CPU pinning on both sides. Each of the two placements used 8 × 896 and 512 × 4,096 shapes. Timings exclude allocation. For the larger FP32 case the warm source median was 0.552 ms versus 0.558 ms direct. Dynamic took 1.025 ms versus 0.561 ms direct. The larger FP16 and BF16 cases took 0.295–0.322 ms across both modes. No general transfer speedup is established. The [runner](validation/round77/README.md) checks explicit completion before reading the host result. It does not prove overlap with GPU computation.

### Crossing the attention partition boundary

The [all-layer Qwen transfer](validation/round78/README.md) grew from a 509-token prompt to a cache of 516 positions. In each mode 360 calls used one partition and 480 merged two. All 24 layers used shuffled physical pages for cached decode. Eight greedy tokens matched the original Transformers control and relative logit L2 was 8.52e-7.

For prefill and eight generated tokens the [warm medians](evidence/round78/results.json) were 298.85 ms native and 477.72 ms translated in source mode, 298.61 and 507.11 ms in dynamic mode. The substituted path maintains both caches, validates indices on the host and invokes separate scatter and decode kernels. It was 60–70% slower here. This test does not isolate the cost of each operation or benchmark vLLM serving.

### Several shared arrays in one CUDA block

[84 cases](validation/round79/README.md) across two placements, three kernels, seven lengths and two offsets matched NumPy exactly, including output guards. The translated warm median was lower than direct MPS in 79 cases. At 1,048,591 elements with no offset, the two-array source operation took 0.533 versus 0.929 ms. Three arrays took 0.442 versus 1.083 ms. A separate restricted-pointer arithmetic kernel took 0.305 versus 0.516 ms. [Recorded samples](evidence/round79/results.json) include the saved Wan latent. mpsify and TorchDevice stopped at the CuPy import here.

The initial MPS reference used functional padding outside the transformed project. It returned incorrect values for large vectors. The measured reference explicitly concatenates fill values, independently checked against NumPy. These numbers do not measure a CUDA GPU.

### Wan reference spatial resolution

At 1,280 × 704, 17 frames, 20 steps, guidance 5 and shift 5, [source-mode denoising](evidence/round80/results.json) took 331.89 seconds, excluding load and placement. Driver allocation sampled at step boundaries peaked at 17.59 GiB. The latent standard deviation rose from 0.89 to 3.82 in the last five steps. The same trend occurred at 640 × 384.

Diffusers 0.35.2 raised a temporal size mismatch in its tiled VAE path, consistent with the [upstream Wan 2.2 tiling issue](https://github.com/huggingface/diffusers/pull/12191). The smaller 24 × 40 latent was below both internal thresholds of 28 and 44, even with tiling enabled. The 44 × 80 latent entered that path. [Standard decoding](validation/round80/README.md) of the initial frame succeeded in 21.08 seconds but 30.06% of channel values were clipped. The grid and blur failed [visual review](validation/round80/review.json). No full clip was decoded at this size. Increasing spatial resolution alone did not resolve the quality failure.

### Long vector padding and cropping

A [repeatable control](validation/round81/README.md) found 42 mismatches in 60 cases on the previous runtime. Direct torch.constant_pad_nd and mixed negative bounds still reached native MPS. The extended implementation matched CPU values exactly in all 120 cases across both modes, three floating dtypes, two lengths and five padding patterns. For the 230,400-element Wan latent the median of warm case medians was 0.195 ms source and 0.197 ms dynamic. At 1,048,591 elements it was 0.224 and 0.214 ms. The [timings](evidence/round81/results.json) exclude CPU validation. This one-dimensional issue does not explain the earlier video quality failure on CPU.

### Wan 2.2 with Flow Match Euler

The [TI2V 5B comparison](validation/round82/README.md) used the same pretrained transformer, independently encoded CPU prompts, seed 108, 20 steps, shift 5, guidance 5 and 640 × 384 × 17 output as the original guided run. The test supplied Diffusers FlowMatchEulerDiscreteScheduler explicitly. Its time grid also differs from UniPC, so this comparison cannot isolate the solver alone. Neither the upstream model files nor MetalPort defaults changed.

| Placement | Denoising in seconds | Latent versus native |
|---|---:|---|
| Native MPS | 68.85 | Reference |
| Source | 68.99 | Byte-identical |
| Dynamic | 69.14 | Byte-identical |

These are single synchronized runs excluding setup, model placement, encoding prompts and decoding. A single separate FP32 MPS decode of the common latent took 76.74 s. Source denoising plus decoding took 145.73 s, excluding those other stages. The small timing spread does not establish a speed advantage. [Measurements and hashes](evidence/round82/results.json)

The final latent standard deviation fell from 3.70 with UniPC to 1.18 with Euler. Clipped channels fell from 56.69% to 11.84% across the full clip. [Review](validation/round82/review.json) included all frames on a contact sheet and frames 0, 8 and 16 at full size. The boat, mountains and lake stayed coherent with subtle motion. Some highlights remained bright and the sail tip was cropped. This is one short text-conditioned generation. The default solver remains a failed control. The higher resolution Euler case, 121-frame generation, image conditioning and other checkpoints have no passing result here.

### Packed HunyuanVideo projections

The [range-limited test](validation/round84/README.md) sampled 64 × 2,048 real weights from each of four block zero projections. The Q4_K_M file uses Q5_K for packed image QKV and Q4_K for the feed-forward input. All eight measured comparisons returned identical FP16 arrays to unmodified Diffusers on CPU and MPS. The sampled FP32 linear outputs also matched the corresponding MPS projections using those rounded arrays.

| Projection | Direct / translated source ms | Direct / translated dynamic ms | Quantized weight relative L2 vs FP32 |
|---|---:|---:|---:|
| Query | 1.586 / 0.307 | 1.379 / 0.307 | 3.37% |
| Key | 0.658 / 0.169 | 0.710 / 0.177 | 3.27% |
| Value | 0.644 / 0.162 | 0.711 / 0.166 | 3.14% |
| Feed-forward input | 0.577 / 0.165 | 0.608 / 0.171 | 8.38% |

Warm medians for unpacking alone improved by 3.49–5.17×. The independent gguf decoder uses higher precision, giving at most 0.097% relative L2 difference from the FP16 arrays. Projection error against original FP32 weights on 17 random inputs ranged from 3.23% to 8.47%. These [samples](evidence/round84/results.json) do not measure the whole transformer, generation quality or model speed. The smaller checkpoint remains experimental.

### Multi-stage shared memory kernels

The previous source planner rejected both [CUDA inputs](validation/round85/fixtures.py). Across two placements, eight lengths, two kernels and two destination offsets, all 64 comparisons matched independent NumPy output and untouched guards exactly. A saved Wan 2.2 Euler latent and a HunyuanVideo query weight sample supply two of the eight input lengths. This measures only the array operations. Neither video pipeline uses these test kernels.

| Kernel and length | Direct / translated source ms | Direct / translated dynamic ms |
|---|---:|---:|
| Two phases, 131,072 | 0.239 / 0.202 | 0.232 / 0.179 |
| Three phases, 230,400 | 0.351 / 0.201 | 0.395 / 0.191 |
| Two phases, 1,048,591 | 1.136 / 0.330 | 1.116 / 0.545 |
| Three phases, 1,048,591 | 1.053 / 0.459 | 0.927 / 0.329 |

These zero-offset figures are synchronized medians from seven warm trials in alternating order. The translated median was lower than direct MPS in 63 of 64 cases across both offsets. The [samples](evidence/round85/results.json) separate setup and first calls. mpsify and TorchDevice both stopped at the CuPy import in the comparison environment. No CUDA hardware comparison was made. [Reproduction](validation/round85/README.md)

### Named launches and static branches

The M5 passed 128 of 128 FP32 cases with exact NumPy agreement in both placement modes. For the two phased CUDA extensions, 61 of 64 medians beat direct PyTorch MPS and the median paired speed ratio was 1.32×. For the two specialized Triton loops, 54 of 64 medians were faster, with a median ratio of 1.12×. The slowest ratios were 0.82× and 0.92× respectively. Each case alternated the two implementations and used seven synchronized warm trials. Input creation, first calls and validation were excluded.

Both comparison environments lacked Triton, so no competitor latency ratio is available. The Wan and HunyuanVideo inputs exercise the kernels only. [Evidence](evidence/round86/results.json) · [Reproduction](validation/round86/README.md)

### HunyuanVideo dual-stream block

One pretrained HunyuanVideo 1.5 transformer block, measured in separate M5 processes with fallback disabled. The unpack column sums the synchronized warm medians for ten resident packed matrices. The block columns give forward medians with FP16 weights already unpacked, by number of video and text tokens. All times are in milliseconds.

| Path | Unpack | 20 + 7 | 128 + 17 | 576 + 32 |
|---|---:|---:|---:|---:|
| Native MPS | 74.32 | 3.46 | 4.76 | 12.32 |
| mpsify | 74.46 | 3.36 | 4.70 | 12.02 |
| TorchDevice | 75.02 | 3.86 | 4.93 | 12.26 |
| MetalPort source | 10.30 | 3.35 | 4.76 | 12.14 |
| MetalPort dynamic | 10.30 | 3.68 | 5.35 | 12.16 |

The unpacking speedup was 7.21× against the separate native process. All five paths produced the same image and text output bytes for all three inputs. Forward times were close, with dynamic slower on the middle case. Relative L2 error against a CPU FP32 forward with the same unpacked weights was below 0.075%. Matrix samples differed from the original FP32 checkpoint by 3.11–8.49% due to quantization. This experiment does not establish full-video quality or speed.

[Reproduction](validation/round87/README.md) · [Timings and hashes](evidence/round87/results.json)

### Streaming the HunyuanVideo transformer

All five paths matched at the output of each of the 54 dual-stream blocks and at the final projection. The 5.09 GB Q4_K_M checkpoint was verified against its published SHA-256. Each process used the same upstream Diffusers 0.37.1 model and the same streaming harness. A seeded 2 × 8 × 8 latent, short synthetic text states and a single timestep keep this test small. It is a transformer comparison only.

| M5 path | Warm forward | Inside block loading | Highest sampled driver memory |
|---|---:|---:|---:|
| Native MPS | 4.904 s | 4.583 s | 1.11 GiB |
| mpsify | 4.885 s | 4.571 s | 1.11 GiB |
| TorchDevice | 4.894 s | 4.578 s | 1.11 GiB |
| MetalPort source | **1.298 s** | 0.984 s | 1.07 GiB |
| MetalPort dynamic | 1.324 s | 0.998 s | 1.07 GiB |

Source mode was 3.78× as fast as the native streaming control. Almost the entire saving came from materializing each layer, including Metal Q4_K and Q5_K unpacking. This advantage depends on how often packed weights are reloaded. It does not predict a speedup for a model that stays unpacked in memory or for a full video.

Times are medians of three synchronized passes after a separate traced pass. Setup, checkpoint hashing and imports are excluded. The loading column is part of the forward time and includes file reads, device transfer, unpacking, strict assignment and synchronization for 54 blocks. Driver memory was sampled after each block and excludes CPU and filesystem cache usage. The same original meta tensors are restored after each block for every backend. TorchDevice's default redirection prevented release with an earlier to_empty approach. [Method](validation/round88/README.md) · [Evidence](evidence/round88/results.json)

### HunyuanVideo text to video

The M5 generated 17 frames at 384 × 224 from an underwater goldfish prompt with the pretrained HunyuanVideo 1.5 480p text-to-video checkpoint and the Q4_K_M transformer. The H.264 review copy runs for 1.13 seconds at 15 fps. All 17 frames show a recognizable orange fish against turquoise water with moving fins and rising bubbles. The fish faces left despite the rightward direction in the prompt. Its tail is partly cropped and fine detail is soft.

The CPU prompt stage used the original BF16 Qwen text encoder. Both inputs fit without truncation and had no quoted glyphs. Diffusers supplied masked zeros for the ByT5 branch. The denoiser retained one masked glyph token and one masked image token. All three paths use that padding choice, identical FP16 inputs, seed 89, 20 FlowMatch Euler steps, shift 5 and guidance 6. The pipeline issued 40 transformer calls. The standalone FP16 decoder ran once on MPS with tiling disabled. Implicit CPU fallback was disabled throughout.

[Method and commands](validation/round89/README.md) · [Visual review](validation/round89/review.json) · [Measurements](evidence/round89/results.json)

| M5 path | Denoiser setup | 20 guided steps | Median warm forward | Three-stage sum |
|---|---:|---:|---:|---:|
| Native MPS | 2.61 s | 249.64 s | 6.23 s | 317.87 s |
| MetalPort source | 2.67 s | 109.25 s | 2.69 s | 177.47 s |
| MetalPort dynamic | 2.63 s | **106.24 s** | 2.65 s | **174.47 s** |

All 40 prediction hashes and the complete final latent file matched across all three runs. With identical packed weights, placement, streaming and prompts, dynamic denoising was 2.35× as fast as native MPS using stock Diffusers unpacking. The memory samples after transformer calls reached 6.67 GiB of driver allocation on MetalPort. They exclude transient peaks and other processes. The largest benefit came from repeatedly unpacking the transformer weights. Do not apply this ratio to an already resident uncompressed model.

The three-stage sum adds one shared CPU encoding (31.07 s) and one shared VAE decode (37.15 s) to each denoising time. The resulting ratio was 1.82× for dynamic mode versus native. This excludes setup, downloads, process startup and MP4 encoding. These are single generation runs per mode. The warm forward median excludes the first guided pair. The round 87 competitor numbers are for one block and round 88 used a smaller synthetic input. Neither is a whole-video competitor result.

### Streaming Qwen transfer

The same loader ran all 24 layers of pretrained Qwen with four cached predictions and three warm repetitions after a cold run. Each streamed result matched the full FP32 logits of the resident MPS model exactly. At layer-loading boundaries, live tensor samples reached 624 MB compared with 1,979 MB for the resident model. The tradeoff was substantial. Source mode took 656 ms versus 68 ms resident, and dynamic mode took 684 ms versus 68 ms resident, using median warm times. The file-backed loader re-reads CPU tensors and transfers each layer for every token. Keep this model resident when memory permits. [Validation script](validation/round89/transfer.py) · [Evidence](evidence/round89/results.json)

### CUDA branch tree comparisons

The prior runtime rejected all three branch kernels and their inline tensor bindings. On M5 both new paths matched independent NumPy arithmetic in all 96 cases across source and dynamic placement. Each case used nine synchronized warm measurements per path with rotating timing order and separate first-call samples.

| API | Cases faster than direct MPS | Median paired speed ratio | Lowest ratio |
|---|---:|---:|---:|
| CuPy RawKernel | 85/96 | 1.14× | 0.86× |
| Inline tensor binding | 85/96 | 1.16× | 0.90× |

Both paths beat the direct PyTorch expressions on each of the 24 cases using saved Wan and HunyuanVideo latents. Those timings measure only elementwise operations. mpsify and TorchDevice stopped at the missing CuPy import, so neither has a matched runtime comparison. [Samples](evidence/round90/results.json) · [Reproduction](validation/round90/README.md)

### Launch-selected Triton loop stops

Both placement modes passed all 128 finite FP32 cases against NumPy. The two vector recurrences use four combinations of kernel and stop, eight input sets and two storage offsets. All 1,024 measured MetalPort launches reached generated Metal. Six invalid launches per mode preserved the destination. The M5 suites also check CPU FP16, BF16 and FP32 results across valid stops and rejection before grid evaluation.

| Input | Faster than direct MPS | Median paired speed ratio |
|---|---:|---:|
| Synthetic | 74/96 | 1.06× |
| Wan latent | 16/16 | 1.87× |
| HunyuanVideo latent | 15/16 | 1.17× |
| All | 105/128 | 1.09× |

Each ratio uses the medians of seven warm synchronized calls. Ratios ranged from 0.88× to 5.39×. The [measurements](evidence/round91/results.json) separate first calls and import time. These are vector operations on saved inputs. Neither video generator ran in this test. The comparison environments for mpsify and TorchDevice lacked Triton, so no competitor timing is reported. [Reproduction](validation/round91/README.md)

### Scalar arguments in tensor bindings

The [M5 results](evidence/round92/results.json) cover 192 comparisons of branch, grid-stride and plane kernels in source and dynamic placement. RawKernel, inline and three-file CUDA bindings each matched NumPy exactly on every trial. Median speed ratios against direct PyTorch MPS were 1.17×, 1.21× and 1.20× respectively. Each won 169 of 192 cases. The slowest relative inline case was 0.89×. Each path has a separate first sample and five warm synchronized trials. The old runtime accepted the raw kernels and rejected all three wrappers. Both competitor environments stopped at the fixture's CuPy import. There is no competitor latency result. Saved Wan and HunyuanVideo latents provide operator inputs only. [Reproduction](validation/round92/README.md).

### FlashInfer split cache and Metal merge

[Results](evidence/round93/results.json) · [Reproduction](validation/round93/README.md)

The 60 single-request tests used FP32, FP16 and BF16 in both placements. Maximum finite log2 normalizer error was 0.00000290 against CPU double precision. Maximum relative output error was 0.00168. The 48 prefill cases also combined disjoint masks using both multi-state and successive pair merges. The two competitor environments stopped at the FlashInfer import.

A Transformers test hook split the last token from the preceding cache in every Qwen decode layer. Each timed run included prefill and seven cached calls. All eight greedy IDs matched the native SDPA control, with full-logit relative error below 0.0000011. Four warmed trials per path followed the first sample. Values are synchronized medians in ms.

| Placement | PyTorch merge | Fused Metal merge | SDPA during fused run |
|---|---:|---:|---:|
| Source | 200.85 | 165.67 | 133.74 |
| Dynamic | 220.31 | 198.47 | 135.29 |

The Metal pair kernel reduced total time by 17.5% and 9.9% in separate runs. Both split paths still cost more than ordinary single-cache SDPA. The tests use short prompts. Serving throughput and CUDA latency are unverified.

### Repeated timing and storage release

[96 translated intervals](evidence/round94/results.json) used four reusable event pairs across both placements on PyTorch 2.9.1 and isolated 2.14.0. All 480 repeat queries returned the cached result. Across 32 products of 1,024 × 1,024 FP32 matrices, native event medians were 18.52–18.56 ms and translated medians were 18.55–18.57 ms. The [bounded runner](validation/round94/README.md) verified 48 nonblocking round trips, including 24 with pinned host buffers. An untimed event fence released the retained intermediate storage after each exact copy. Overlap between queues and concurrent transfer speed are unverified.

### Splitting all Qwen feed-forward layers

[Two local Gloo ranks](evidence/round95/results.json) split the 4,864 intermediate features of each of the 24 Qwen2.5 0.5B Instruct gated feed-forward layers evenly between CPU and MPS. All eight tokens matched native MPS in each placement. Relative full-logit error was 0.00000140. Three warmed trials followed the first sample for each configuration.

| Placement | Native MPS | Sharded | Time ratio |
|---|---:|---:|---:|
| Source | 133.03 ms | 470.01 ms | 3.53× |
| Dynamic | 133.73 ms | 463.92 ms | 3.47× |

Live MPS tensor allocation after loading fell from 1,976,131,584 to 1,348,558,848 bytes (31.8%). This excludes CPU allocations and describes one boundary, not peak or total unified memory. Each run completed 768 reductions per rank. The [runner](validation/round95/README.md) separately records setup and tests mismatched manifests, a missing file, crossed forward order and post-teardown access. Native execution finished first so the split run did not keep a copy of the dense model on MPS.

### Triton loops with feature flags

The [384 M5 comparisons](evidence/round96/results.json) combined a launch-selected loop stop with one or two independent flags. The translated path matched NumPy on every invocation in both placements. Synchronized medians favored MetalPort in 299 cases and direct PyTorch MPS in 85. Median native time divided by translated time was 1.09× overall, ranging from 0.82× to 5.62×. On the Wan and HunyuanVideo operator inputs the respective medians were 1.85× and 1.21×. Video generation was not timed in this test. Each case used one first call and seven warmed samples. The local competitor environments could not import Triton. [Reproduction](validation/round96/README.md).

### Multiple kernels in one CuPy module

[192 M5 comparisons](evidence/round97/results.json) measured three kernels loaded together and two extension interfaces. All outputs matched NumPy in source and dynamic placement, including offset views and six synthetic shapes alongside Wan and HunyuanVideo operator inputs. Ratios use direct PyTorch MPS time divided by translated time. Each case records the first call separately and rotates the order for five warmed synchronized trials.

| Interface | Median | Wins | Slowest relative case |
|---|---:|---:|---:|
| RawModule | 1.19× | 169/192 | 0.81× |
| Inline tensor binding | 1.20× | 173/192 | 0.86× |
| Multi-file tensor binding | 1.20× | 171/192 | 0.79× |

The older runtime rejected these three signatures. Both comparison packages stopped at the CuPy import. [Reproduction](validation/round97/README.md) includes the previous rejection and both launch paths. No NVIDIA timing or end-to-end video speedup is implied.

### Native queues and held-out kernels

[Round 98 measurements](evidence/round98/results.json) · [Reproduction](validation/round98/README.md) · [Opt-in requirements](COMPATIBILITY.md#native-queues-and-allocator)

On M5 with implicit fallback disabled, both installed PyTorch 2.9.1 source and extracted wheel passed 381 tests. The isolated PyTorch 2.14 build also passed native stream tests from both trees. All 24 paired trials saw both worker queues pending before the dependency wait. Results matched serial execution exactly. Source medians after the first call were 5.15 ms serial and 5.47 ms with queues in source placement, 5.18 and 5.53 ms in dynamic placement. This measures end-to-end ordering overhead. There was no speedup. The default pool reserved 32 MiB for a 4 MiB tensor, kept the reserve after release, reused it and released cached memory on request. Peak counters survived until reset. All 40 pinned nonblocking round trips matched the original data after synchronization.

Each number below is the median across cases of direct MPS time divided by MetalPort time, using synchronized warm medians. Values above one favor MetalPort. Startup and first calls are separate.

| Case | Per mode | Source | Dynamic |
| --- | ---: | ---: | ---: |
| PyTorch ATen trio | 12 | 0.971× | 0.690× |
| CuPy current stream | 6 | 1.064× | 0.966× |
| Tuned Triton add | 20 | 0.949× | 1.054× |
| FlashInfer ALiBi, 2.9.1 | 26 | 0.929× | 0.901× |
| FlashInfer ALiBi, 2.14 | 26 | 0.965× | 0.887× |

The unchanged [PyTorch CUDA file](https://github.com/pytorch/extension-cpp/blob/9f8446e25710c83d85ec26fc55f3ebed2b937767/extension_cpp/extension_cpp/csrc/cuda/muladd.cu) and a separate RawKernel fixture matched exactly. Thirteen invalid changes or calls were rejected per placement. The [Triton tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/01-vector-add.py) function ran unmodified and with a test tuning decorator. Each mode recorded 10 searches and 150 hits. mpsify and TorchDevice lacked the required registered operator or CuPy, Triton and FlashInfer imports in the comparison environments. No timing ratio is available for them.

At 513 queries, 1,025 keys and 8 query heads over 2 KV heads, the tiled FP32 ALiBi path peaked at 53,083,904 extra bytes versus 91,129,600 for dense MPS with expanded KV heads, a 41.7% reduction in live tensor allocation. Smaller cases often took longer. Checks against CPU FP64 covered 104 attention cases across both builds and modes.

| Pretrained layer 3 cached token | All MPS | CPU + MPS via Gloo |
| --- | ---: | ---: |
| V3 source | 26.04 ms | 40.03 ms |
| V3 dynamic | 27.97 ms | 36.08 ms |
| R1 source | 25.93 ms | 35.91 ms |
| R1 dynamic | 26.19 ms | 36.27 ms |

The two-token prefix ran locally. Eight routed experts and one shared expert then used checked FP8 slices repackaged into temporary files. The known routing set is specific to this test. Four warm repeats followed the first call. Routes and cached prefixes stayed exact. Relative L2 stayed below 1.01e-8 against local MPS and 8.86e-8 against CPU. Both ranks rejected mismatched files and scale names. This tests one layer and one decode step. Full generation and peer accelerator performance remain unmeasured.

### Automatic registration and fused math

[Round 99 data](evidence/round99/results.json) · [Reproduction](validation/round99/README.md) · [Scope](COMPATIBILITY.md#automatic-source-registration)

Source and extracted wheel each passed 387 tests. Each ratio is the median across cases of direct MPS time divided by MetalPort time, excluding initialization and first calls. Values above one favor MetalPort.

| Workload | Cases per mode | Source | Dynamic |
| --- | ---: | ---: | ---: |
| Liger GEGLU forward and explicit backward | 18 | 1.199× | 1.105× |
| PyTorch extension trio with automatic registration | 14 | 0.974× | 0.697× |
| Seven CUDA math functions in one RawKernel | 16 | 1.122× | 1.069× |
| Capped ALiBi on 2.9.1 | 26 | 1.060× | 1.002× |
| Capped ALiBi on isolated 2.14 | 26 | 0.990× | 0.983× |

Both extracted [Liger kernel bodies](https://github.com/linkedin/Liger-Kernel/blob/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/geglu.py) passed against FP64 autograd with relative L2 below 2e-6 in FP32, 0.001 in FP16 and 0.008 in BF16. The direct MPS reference returns fresh gradients. The kernels overwrite their two gradient destinations. The unchanged [PyTorch companion](https://github.com/pytorch/extension-cpp/blob/9f8446e25710c83d85ec26fc55f3ebed2b937767/extension_cpp/extension_cpp/csrc/muladd.cpp) and CUDA implementation produced exact results on strided and contiguous inputs without manual registration. Larger workloads can still lose time on copies and dispatch.

The RawKernel matched FP64 within 1.06e-6 absolute on synthetic tails and saved Wan and HunyuanVideo latents. mpsify and TorchDevice stopped on the missing Triton and CuPy imports, so neither yielded a timing comparison. The latent tests are operator measurements. For 513 × 1,025 capped attention with eight query heads and two KV heads, HND source placement on 2.14 took 4.55 ms versus 5.86 ms for expanded dense MPS. Extra peak allocation was 53,050,880 versus 91,129,600 bytes. Smaller cases had mixed results.

### Live routing and checkpoint partitions

[Round 100 data](evidence/round100/results.json) · [Tests and reproduction](validation/round100/README.md) · [API](COMPATIBILITY.md#distributed-routing-and-stage-ownership)

The installed M5 runtime passed 391 tests from source and 391 from the extracted wheel with implicit fallback disabled. Each figure below is a synchronized warm median in milliseconds. DeepSeek covers two-token prefill plus one cached position through pretrained **layer 3 only**, with four repeats after the first call. Qwen covers eight generated IDs with three repeats after the first run.

| Workload | Local MPS | CPU + MPS |
| --- | ---: | ---: |
| V3 source | 68.00 | 98.54 |
| V3 dynamic | 68.77 | 103.69 |
| R1 source | 69.29 | 102.13 |
| R1 dynamic | 68.33 | 105.48 |
| Qwen source | 172.00 | 232.82 |
| Qwen dynamic | 158.83 | 257.53 |

The upstream DeepSeek router selected 22 distinct routed experts plus a shared expert in 26 calls per pass. Both ranks completed 260 routed reductions per placement. Routes matched the independent CPU calculation. The live MLA cache values matched local MPS exactly. Full-output relative L2 was below 8.77e-8 against CPU and 2.52e-8 against MPS. Both ranks rejected four invalid cases per checkpoint and then resumed valid work. Preloading the available slices does not validate an entire checkpoint.

Qwen generated the same eight IDs in both placements. Relative L2 across logits was 3.43e-6 or less. MPS live tensor allocation after load fell 36.2%, from 1,976,131,584 to 1,260,333,568 bytes. Rank one held another 715,798,016 bytes of weights in shared system memory. The split took 1.35× and 1.62× as long as direct MPS. This arrangement lowers MPS allocation without reducing the total weight footprint on a unified-memory Mac. In two isolated peer-loss tests the controller returned an error after about 12 seconds, at the configured timeout. No result or reusable stage was returned. These are CPU and MPS processes on one machine. Accelerator-to-accelerator failure handling remains untested.

### Rotary layouts in cached generation

[Measurements](evidence/round101/results.json) · [Reproduction](validation/round101/README.md) · [Supported layouts](COMPATIBILITY.md#rotary-head-pairs)

The unchanged [Liger rotary module](https://github.com/linkedin/Liger-Kernel/blob/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/llama4_rope.py) passed 42 cases per placement including conjugation, grouped heads, masked tails, multiple tiles and storage offsets. Maximum relative L2 versus complex FP64 was 6.06e-8 in FP32, 2.80e-4 in FP16 and 0.00217 in BF16. Median direct MPS time divided by translated time was 3.06× in source and 2.53× in dynamic placement. The direct reference allocates fresh outputs, while the Liger module updates its inputs. mpsify and TorchDevice stopped at the required Triton import. These are module measurements. No full Llama 4 generation was tested.

| Eight Qwen tokens, warm median | Native Transformers | Interleaved with conversion | Direct split halves |
| --- | ---: | ---: | ---: |
| Source | 158.64 ms | 157.85 ms | 155.34 ms |
| Dynamic | 158.78 ms | 158.86 ms | 155.46 ms |

Each path ran five times with the first call excluded. All eight IDs matched across all trials. Interleaving before the translated kernel and converting back yielded relative L2 below 8.01e-7 for logits and 1.09e-7 for cache tensors. The direct FP32 helper matched native logits and cache tensors exactly. Its medians were about 2% faster on this short prompt, too little evidence for a general speed claim. Both source and wheel passed all 394 tests.

### Multimodal rotary sections

[Results](evidence/round102/results.json) · [Reproduction](validation/round102/README.md) · [Supported layouts](COMPATIBILITY.md#sectioned-head-pairs)

The [Liger Qwen2-VL rotary source file](https://github.com/linkedin/Liger-Kernel/blob/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/qwen2vl_mrope.py) passed 36 cases per mode on M5. Three table selections and both directions ran with independent head counts, non-power-of-two shapes and empty sections. Relative L2 against complex FP64 stayed below 3.69e-8 in FP32, 3.07e-4 in FP16 and 0.00297 in BF16. Fourteen invalid programs or launches were rejected per mode.

Median direct MPS time divided by translated time was 3.17× for source placement and 2.55× for dynamic placement. The eager reference allocates fresh results and constructs phase slices. The translated implementation writes in place. The mpsify and TorchDevice comparison environments lacked Triton. These are single-operator measurements. The explicit inverse wrapper does not establish autograd or whole Qwen2-VL support. Both regression suites passed 396 tests.

### Cross-checking generated source

[Round 103 results](evidence/round103/results.json) · [Generator and reproduction](validation/round103/README.md)

Twenty-four seeded FP32 arithmetic programs each ran at three lengths in both placements. Each translated path used one Metal kernel. Compared with independently evaluated CPU FP64, the largest absolute error was 5.91e-7 or less. Each mode rejected all 120 altered addresses, masks, bounds or launch sizes. Source and extracted wheel passed 399 tests.

| Direct eager MPS time divided by translated time | Source | Dynamic |
| --- | ---: | ---: |
| Triton pointwise | 1.132× | 1.197× |
| CuPy RawKernel | 1.133× | 1.265× |
| PyTorch inline extension | 1.185× | 1.208× |

These are median ratios over the 72 cases in each mode. They include Python dispatch and synchronized execution, with first calls recorded separately. The direct expression and inline extension allocate their results. The Triton and CuPy callers supply output storage. The two competitor environments stopped at missing Triton and CuPy imports. This tests a constrained expression family and finite inputs. CUDA driver behavior, cross-device numerical parity and model speedups require separate measurements.

### Batched decode from page tables

[Round 104 measurements](evidence/round104/results.json) · [Reproduction](validation/round104/README.md) · [Supported requests](COMPATIBILITY.md#batched-paged-decode)

In 144 operator comparisons, the new M5 kernel read physical pages directly. Relative L2 versus CPU FP64 stayed below 4.41e-7 for FP32 and 0.00172 overall. The reference reconstructed dense keys and values per request on MPS. Median reference time divided by kernel path time was 3.44× in source mode and 3.28× in dynamic mode. Planning and first calls are recorded separately. Both competitor environments lacked FlashInfer. These ratios do not measure native NVIDIA or FlashInfer execution.

| Eight Qwen IDs | Native SDPA | Repaginated decode |
| --- | ---: | ---: |
| Source | 133.38 ms | 145.96 ms |
| Dynamic | 134.92 ms | 148.37 ms |

The transfer used real Qwen decode caches in every layer and native prefill. The second path includes forming pages from dense caches, so starting from dense tensors cost 9.4–10.0% more than native SDPA. Both placements retained all IDs. Relative L2 was below 6.34e-7 for logits and 1.27e-7 for cache contents. Keep native dense execution for dense callers. There were 840 paged attention calls per mode across five runs. The source and extracted wheel suites each passed 404 tests.

The same source and wheel also passed a separate [native queue and allocator rerun](validation/round104/native.py) on the opt-in PyTorch 2.14 build. Both workers had pending work in 24 of 24 trials. All 40 pinned round trips matched. Queue medians were 5.48–5.55 ms versus 5.14–5.16 ms for serial execution. The installed PyTorch 2.9.1 was left unchanged.

### GPU MODE matrix extension and Qwen transfer

The original [GPU MODE example](https://github.com/gpu-mode/profiling-cuda-in-torch/blob/333ba64033f6fdcbd690bf47f3529f833e45e0c1/load_inline.py) failed at binding resolution in round 104. It now runs unchanged on the M5 in both placements. Both pinned competitors reached a missing CUDA_HOME requirement. The [measurements](evidence/round105/results.json) include five matrix shapes per mode. The extension and native multiplication matched CPU FP32 exactly, including odd sizes and offset inputs. Native torch.square differed by at most 1.91e-6.

| 1,025 × 1,023, median of nine synchronized trials | Native square | Generated Metal | Native multiply |
| --- | ---: | ---: | ---: |
| Source | 0.345 ms | 0.354 ms | 0.227 ms |
| Dynamic | 0.363 ms | 0.467 ms | 0.233 ms |

Importing the example and running its demonstration took 167–171 ms separately. Native multiplication was faster on the largest matrix. The [transfer experiment](validation/round105/generate.py) temporarily used the translated square at all 49 RMSNorm sites of pretrained Qwen2.5-0.5B-Instruct. All eight greedy tokens matched. Relative L2 error stayed below 8.30e-7 for logits and 1.00e-7 for the KV cache. Four warm eight-token runs had median latency of 145.92 ms versus 147.69 ms native in source placement and 148.54 ms versus 148.36 ms in dynamic placement. These small differences do not establish a model speedup. No automatic substitution is enabled.

[Reproduction and limits](validation/round105/README.md) · [Compatibility](COMPATIBILITY.md#inline-cuda-matrix-wrappers)

### Guarded activation transfer

The [round 106 fixtures](validation/round106/fixtures.py) previously failed CUDA source checks and Triton translation. Clipping now matched NumPy exactly in both placements on six synthetic inputs and the saved Wan and HunyuanVideo latent arrays. These are operator tests. Both pinned competitors stopped at missing CuPy and Triton imports.

| M5 median in ms | Native | Inline CUDA via Metal | CuPy via Metal | Triton via Torch |
| --- | ---: | ---: | ---: | ---: |
| 1,048,575 elements, source | 0.352 | 0.401 | 0.464 | 0.525 |
| 1,048,575 elements, dynamic | 0.456 | 0.460 | 0.512 | 0.683 |
| MobileNetV2, source | 6.61 | 6.49 | — | 7.74 |
| MobileNetV2, dynamic | 6.86 | 8.10 | — | 9.70 |

The classifier used the same local image and pretrained weights for each trial. The test temporarily routed 35 ReLU6 sites through either extension or Triton code. Every FP32 logit matched native MPS exactly. The native implementation remains the default. Operator timings use eight synchronized warm samples and classifier timings use six. Separate setup took 73–75 ms for the kernels and 255–271 ms for the model and image.

[Reproduction](validation/round106/README.md) · [Raw samples](evidence/round106/results.json) · [Scope](COMPATIBILITY.md#guarded-returns-in-elementwise-kernels)

### Prefill from page tables

The [FlashInfer prefill wrapper](COMPATIBILITY.md#batched-paged-prefill) ran 72 cases per placement with implicit fallback disabled on the 10-core M5. Tests covered uneven query lengths, shared page prefixes, causal windows and unmasked attention in FP32, FP16 and BF16. Against dense CPU FP64, maximum relative output L2 was 3.60e-7, 2.10e-4 and 1.65e-3 respectively, rounded up. Base-two log normalizers passed with absolute tolerance 1e-4 and relative tolerance 1e-5.

| Placement | Plan ms | Dense MPS ms | Paged Metal ms | Median paired speedup | Faster cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Source | 0.905 | 1.015 | 0.232 | 4.45× | 59/72 |
| Dynamic | 0.815 | 1.063 | 0.259 | 4.29× | 60/72 |

Each operator time is the median across cases of four synchronized warm measurements after a separate first call. The FP32 MPS control gathers logical tokens, constructs dense masks where needed and loops over requests. The Metal kernel reads physical pages directly. The paired speedup excludes planning. A single use can lose that advantage. The two pinned competitors, mpsify and TorchDevice, both stopped at the missing FlashInfer import, so neither provided a timing.

**Qwen2.5-0.5B-Instruct remained faster with native SDPA.** A temporary hook used paged attention in all 24 layers for a six-token prompt and seven cached steps. The eight greedy tokens matched in both placements. With [matched inference controls](#matched-qwen-inference-controls), the source run took 156.28 ms versus 140.59 ms native and dynamic took 156.34 ms versus 139.72 ms native. These four-run warm medians include planning and repacking each dense cache into reversed four-token pages. Model load, workspace initialization and the first generation are separate. This checks transfer to a pretrained model. It leaves default attention unchanged.

[Reproduction](validation/round107/README.md) · [Raw samples](evidence/round107/results.json)

### Conditional activation checks on CPU

The v0.16 parser rejected both local CUDA examples. The updated parser translated hard sigmoid and hard swish without a model-specific rule. For this [host experiment](validation/round108/README.md), clang++ compiled each input and its generated scalar body as C++ with simulated thread indices. All 16 operator comparisons matched exactly between the two bodies. The largest absolute difference from native PyTorch CPU was 1.20e-7, rounded up. The saved Wan and HunyuanVideo arrays served only as operator inputs.

A separate CPU transfer replaced nine hard sigmoid and 19 hard swish calls in pretrained MobileNetV3 Small. The ordered top five matched native CPU on a photo and its mirror. Relative L2 across the logits was 7.91e-7. The [host evidence](evidence/round108/host.json) establishes arithmetic agreement on these inputs. The [M5 rerun](#guarded-activation-assignments-on-m5) covers device execution separately.

### Liger KL derivative on CPU

The original planner flagged the [extracted Liger derivative kernel](validation/round109/README.md) for review. The new loop translation passed 36 cases per placement across six shapes, two target conventions and three dtypes. Both placements had a worst relative L2 of 0.00180 against FP64, rounded up. The BF16 log-target case at 32 × 32,768 took 1.54 ms in source placement and 1.52 ms in dynamic placement, versus 1.31 and 1.29 ms for their native CPU controls. The [samples](evidence/round109/cpu.json) report one-thread medians over four warm trials with first calls separate.

The classifier transfer used a photo and its mirror. With MobileNetV3 Small predictions as targets, both variants agreed with the FP64 autograd derivative to within 2.27e-8 relative L2. This is an isolated derivative on real logits. Model inference, setup and derivative timing are recorded separately. No M5 or competitive speed claim follows from these CPU tests.

### Guarded activation assignments on M5

The two FP32 kernels passed all 32 operator cases across source and dynamic placement. Outputs from the inline extension and CuPy RawKernel routes matched each other exactly. Worst absolute error against the FP64 reference was below 8e-8. The native controls were PyTorch hard sigmoid and hard swish. Both pinned competitors stopped at the missing CuPy import.

| Median warm time in ms | Native MPS | Inline | RawKernel |
| --- | ---: | ---: | ---: |
| Hard swish, 1,048,575 elements, source | 0.606 | 0.833 | 0.788 |
| Hard swish, 1,048,575 elements, dynamic | 0.354 | 0.759 | 0.802 |
| MobileNetV3 Small, source | 3.897 | 5.022 | 4.891 |
| MobileNetV3 Small, dynamic | 5.016 | 5.539 | 5.974 |

The classifier processed two views together. The test replaced 28 activations in memory, including in-place updates. Both routes preserved all five leading predictions in order on each view with relative logit L2 below 8.21e-7. Native MPS was faster. Operator medians use eight warm samples and model medians use six. Initial model and image preparation took 107–115 ms. Normal desktop compositing was active. First calls, setup times and individual synchronized trials are in the [measurements](evidence/round108/results.json). [Reproduction](validation/round108/README.md#m5-validation).

### Liger KL derivative on M5

Both placements ran the same 36 cases per mode as the [CPU test](#liger-kl-derivative-on-cpu). The extracted derivative kernel ran on MPS with implicit fallback disabled. Maximum relative L2 against FP64 was below 0.00180. In the separate two-view MobileNetV3 Small transfer, the derivative of summed KL divergence matched CPU autograd within 4.17e-8 relative L2. The model supplied the target values. The probe ran after inference and did not train the model.

In the 32 × 32,768 BF16 log-target case the staged translation took 0.459 ms versus 0.290 ms for native MPS in source mode and 0.469 ms versus 0.317 ms in dynamic mode. These are medians of four synchronized warm calls. The [evidence](evidence/round109/results.json) separates import, first call, classifier inference and derivative timings. Both pinned competitors stopped at the missing Triton import. [Reproduction](validation/round109/README.md#m5-validation).

### Fusing tiled row loops

The fused path produced **byte-identical outputs in 72 comparisons** against the previous staged tensor operations. Each placement checked 6,774,852 elements and the untouched borders of padded outputs. The test uses one extracted Liger derivative kernel. It covers both boolean branches, contiguous and pitched storage, unequal row widths, tails and three input precisions.

| M5 placement | Median speedup vs staged | Cases faster | BF16 log-target, 32 × 32,768, staged → fused | Native MPS in fused run |
| --- | ---: | ---: | ---: | ---: |
| Source | 1.07× | 26/36 | 0.404 → 0.206 ms | 0.303 ms |
| Dynamic | 1.22× | 36/36 | 0.468 → 0.424 ms | 0.462 ms |

Each ratio compares matched case medians from four synchronized warm calls per implementation. The builds ran in separate processes with order reversed between placements. Desktop compositing was active. Native controls varied between runs, so small differences and the gap between placements may reflect timing noise. On the smaller two-view classifier targets, only one of the two branches improved in each placement. Classifier inference took place before the measured derivative. The earlier [competitor probes](#liger-kl-derivative-on-m5) stopped at import.

[Method](validation/round110/README.md) · [First calls, warm timings and byte checks](evidence/round110/results.json)

### Masked prefill from page tables

The [masked Metal implementation](COMPATIBILITY.md#custom-masks-on-paged-attention) passed 72 cases per placement. These included boolean masks over shared prefix pages and packed masks for single requests. Compared with CPU FP64, maximum relative output L2 was below 4.56e-7 for FP32, 0.000208 for FP16 and 0.00168 for BF16. The base-two log normalizers passed absolute tolerance 0.0001 and relative tolerance 0.00001. Fully masked rows returned zero and a negative infinite log normalizer. The two pinned competitors stopped at the missing FlashInfer import.

| Placement | Plan ms | Dense MPS ms | Paged Metal ms | Median paired speedup | Faster cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Source | 1.092 | 1.167 | 0.811 | 1.76× | 45/72 |
| Dynamic | 1.086 | 1.017 | 0.523 | 2.27× | 47/72 |

The dense FP32 MPS control gathers logical tokens, applies a boolean mask and loops over requests. Each operator time is a median across cases of four synchronized warm measurements. Speedups are medians of within-case ratios and exclude planning. Plan reuse matters because a single plan can cost more than the attention call. Desktop compositing was active.

**Qwen2.5-0.5B-Instruct** generated all eight expected greedy tokens. The test supplied a packed causal mask at prompt time and a boolean mask on cached steps, with all 24 layers routed through a temporary hook. With [matched inference controls](#matched-qwen-inference-controls), including mask creation, planning and repacking, source took 151.91 ms versus 137.89 ms native SDPA. Dynamic took 156.18 ms versus 138.21 ms native. These are four-run warm medians. Native SDPA remains the default.

[Reproduction](validation/round111/README.md) · [Raw measurements](evidence/round111/results.json)

### KernelBench addition and Qwen residuals

The original [KernelBench example](validation/round112/README.md) now imports and executes directly. The previous MetalPort runtime rejected its binding. Both mpsify and TorchDevice stopped at the CUDA toolkit prerequisite. The GELU module with two exports and additional validation macros failed the binding checks in this run. A [later run](#kernelbench-gelu-and-siglip) verified both exports.

Both placements reproduced the FP32 CPU sums exactly for all five shapes. Each rejected six invalid input pairs. At 1,048,575 elements, source took 0.355 ms versus 0.264 ms for native MPS and dynamic took 0.387 ms versus 0.265 ms. These are medians of nine synchronized warm calls. Import took about 72 ms and the first call was measured separately.

For a transfer check, a temporary hook used the imported operator at both residual additions in each of 24 Qwen2.5-0.5B-Instruct layers. All eight greedy tokens, measured logits and cache tensors matched native MPS exactly in both placements. The four-run warm medians were 141.21 ms versus 141.86 ms native in source and 151.02 ms versus 147.87 ms native in dynamic. Model setup took about 525 ms. The small differences do not establish a generation speedup. [Raw evidence](evidence/round112/results.json).

### Matched Qwen inference controls

The original generation controls in rounds 107 and 111 left autograd enabled on the native path. MetalPort automatically enabled inference mode. The [repeat measurements](validation/round112/recheck.py) used each original runtime snapshot and asserted inference mode with gradients disabled on both paths. The [corrected samples](evidence/round112/results.json) supersede only the earlier Qwen generation comparisons. The original operator tests and recorded data remain available.

| Generation path | Placement | Native SDPA ms | Paged attention ms | Extra time |
| --- | --- | ---: | ---: | ---: |
| Round 107, causal flag | Source | 140.59 | 156.28 | 11.2% |
| Round 107, causal flag | Dynamic | 139.72 | 156.34 | 11.9% |
| Round 111, explicit mask | Source | 137.89 | 151.91 | 10.2% |
| Round 111, explicit mask | Dynamic | 138.21 | 156.18 | 13.0% |

All four comparisons preserved the greedy tokens. Relative L2 stayed below 2.13e-6 for logits and 2.43e-7 for final caches. The paged tests include dense cache repacking. These four-trial medians measure one short generation workload, with normal desktop compositing active.

### KernelBench GELU and SigLIP

The unchanged KernelBench GELU module now runs through both [paired exports](COMPATIBILITY.md#paired-cuda-exports) on M5 with implicit fallback disabled. Both produced identical FP32 outputs across seven element counts (1, 255, 256, 257, 3,073, 602,112 and 1,048,575). Maximum absolute error against the CPU FP64 tanh approximation was 5.64e-7. Each placement rejected eight invalid calls. The pinned mpsify and TorchDevice runs stopped at the missing `CUDA_HOME` prerequisite, so neither provided timings on this Mac.

Synchronized warm medians in milliseconds compare PyTorch MPS GELU with `approximate="tanh"` against the two translated entry points. The operator used nine trials and a preallocated output with a nonzero offset. Each SigLIP trial used fresh output allocations at every site. Setup took about 73 ms for the extension and 285–301 ms for the model probe. Setup and first calls are excluded.

| Workload | Placement | Native MPS | Allocating export | Output argument |
| --- | --- | ---: | ---: | ---: |
| GELU, 1,048,575 elements | Source | 0.392 | 0.930 | 0.737 |
| GELU, 1,048,575 elements | Dynamic | 0.424 | 0.637 | 0.700 |
| SigLIP, both towers | Source | 41.842 | 41.797 | 41.841 |
| SigLIP, both towers | Dynamic | 41.711 | 41.926 | 41.617 |

Native MPS was faster for the isolated operation. The four warm SigLIP trials per variant show no clear end-to-end speed advantage. A temporary validation hook replaced 25 tanh GELU sites across the frozen Google SigLIP base patch16-224 text and vision towers. Both routes preserved the complete three-caption ranking for the sailboat and cats images, with the correct caption first. Relative L2 error stayed below 3.20e-7 for similarity logits, 1.25e-6 for image embeddings and 5.74e-7 for text embeddings. This checks transfer of the operator into an existing model. Only the KernelBench example exercised automatic extension loading.

[Reproduction](validation/round113/README.md) · [Raw samples](evidence/round113/results.json)

### Segmented masks and BF16 generation

On M5, 20 batched prefill cases per placement produced **bit-identical outputs and log normalizers** to 60 isolated boolean-mask calls. The five shapes used two to four requests with shared pages, up to 4,096 keys, both cache layouts and both separate and stacked key/value tensors. Relative output L2 error against CPU FP64 stayed below 0.00167. Both bit orders passed independent packing checks. The pinned competitors mpsify and TorchDevice lacked FlashInfer on this machine.

| Synchronized measurement | Source | Dynamic |
| --- | ---: | ---: |
| Per-request MPS packing loop, ms | 0.625 | 0.567 |
| Segmented Metal packing including boundary checks, ms | 1.227 | 0.733 |
| Median plan time, ms | 0.955 | 0.779 |
| Reconstructed dense FP32 time divided by planned BF16 paged time | 3.85× | 4.19× |
| Native BF16 Qwen SDPA, ms | 134.00 | 127.43 |
| Qwen with boolean paged masks, ms | 149.84 | 158.00 |
| Qwen with segmented masks, ms | 152.46 | 160.17 |

Packing medians use five warm trials per shape. The loop starts with separate masks and builds the byte offsets from known sizes. The segmented API checks a device boundary vector on the host. The loop won on these small batches. The attention ratio uses four warm trials per case and excludes planning. The dense comparison gathers pages and computes in FP32. It does not measure a native fused BF16 baseline. Model setup took 192–198 ms. Model medians include cache repacking and generation for two prompts over eight steps, with four warm trials after the first call.

**The first BF16 greedy comparison failed.** The [precision update](#bf16-paged-attention-precision) below retests the failure. The segmented and boolean paged executions matched each other exactly for tokens, logits and final caches in both modes. Both diverged from native MPS SDPA at token three of the prime-number prompt. The Japan prompt matched all eight tokens. Feeding the native history back to the segmented path isolated one differing prediction out of 16. Relative L2 errors on that replay were 0.02554 for logits and 0.00472 for the cache.

An untimed diagnostic replay compared 192 attention calls on identical native inputs. Of 559,104 elements, 174 paged and 117,679 native values differed from the CPU FP64 reference rounded to BF16. A separate generation run using CPU FP64 attention with the rest of the model on MPS reproduced the native tokens. Smaller individual attention errors did not guarantee the same sequence. No default changed.

[Reproduction and controls](validation/round114/README.md) · [Samples and failure record](evidence/round114/results.json)

### BF16 paged attention precision

The [compensated BF16 shader](COMPATIBILITY.md#bf16-paged-dot-products) recovered the original Qwen prediction at token three. All **48 greedy tokens per placement** matched native MPS SDPA and the independent FP64 attention control, across six prompts in three batches. Boolean and segmented masks produced identical logits and caches to one another. Relative L2 error against native MPS remained as high as 0.02555 for logits and 0.00556 for caches.

On the original native trajectory, the first layer had 30 differences against FP64 rounded to BF16 before the change and zero afterward. Across 192 calls, differences fell from 174 to 27 of 559,104 elements. The extra two pairs had 30 and 33 differences. This test holds the inputs of each attention call fixed. A separate full-generation comparison allows previous layers and tokens to change.

| Two prompts, eight steps each | Placement | Native SDPA ms | Boolean paged ms | Segmented paged ms |
| --- | --- | ---: | ---: | ---: |
| Original | Source | 127.51 | 144.56 | 145.03 |
| Story | Source | 126.96 | 145.15 | 148.78 |
| Facts | Source | 133.45 | 148.97 | 151.00 |
| Original | Dynamic | 124.82 | 155.48 | 159.48 |
| Story | Dynamic | 124.91 | 158.03 | 159.04 |
| Facts | Dynamic | 135.63 | 170.50 | 172.29 |

Each cell is the median of four synchronized warm trials. Setup took 154–201 ms. Paged times include repacking dense caches. Native SDPA remained faster. The two pinned competitors lacked FlashInfer for the prefill test.

An interleaved decode test compared ten cases per placement with nine warm trials each. With a large shared offset in every score, the maximum relative L2 error against FP64 fell from 0.1340 to 0.00168 or less. With ordinary random inputs both paged shaders stayed below 0.00175. The previous shader missed two rounded values across those five random cases and the updated shader missed three. Accuracy can vary by input.

The median ratio of updated to previous decode latency was 1.002 in source mode and 1.005 in dynamic mode. At 4,096 keys on ordinary inputs, the updated paged call took 1.74 ms and 1.65 ms respectively, versus 0.43 ms and 0.42 ms for native dense SDPA. Native inputs were already contiguous with KV heads expanded. The paged shader reads the page table and also writes log normalizers. These measurements support an accuracy improvement on offset-sensitive inputs. The next [parallel decode test](#parallel-paged-decode) revisits that gap.

[Reproduction](validation/round115/README.md) · [Samples](evidence/round115/results.json)

### Parallel paged decode

At 4,096 ordinary BF16 keys the [split kernel](COMPATIBILITY.md#parallel-paged-decode) cut latency from **1.960 to 0.427 ms** in source mode and **1.927 to 0.438 ms** in dynamic mode. Native dense MPS SDPA took 0.433 and 0.413 ms respectively. This compares a single operator with prepared inputs on M5.

| Ordinary BF16 keys | Placement | Dense SDPA ms | Previous paged ms | Split paged ms |
| ---: | --- | ---: | ---: | ---: |
| 512 | Source | 0.198 | 0.335 | 0.218 |
| 512 | Dynamic | 0.169 | 0.333 | 0.219 |
| 1,024 | Source | 0.340 | 1.089 | 0.287 |
| 1,024 | Dynamic | 0.352 | 1.045 | 0.312 |
| 4,096 | Source | 0.433 | 1.960 | 0.427 |
| 4,096 | Dynamic | 0.413 | 1.927 | 0.438 |

The median speedup over the previous paged shader across 16 eligible cases was 1.95× in source mode and 1.89× in dynamic mode. Each timing uses nine synchronized warm trials. The dense control used pre-expanded K/V and omitted log normalizers. Paged times include partial storage and reduction. Relative output L2 error against FP64 was below 0.00173 across ordinary and large-offset BF16 inputs. The 72 irregular page cases per placement passed in FP16, BF16 and FP32. The pinned mpsify and TorchDevice probes lacked FlashInfer on this host.

#### Qwen after a 1,024-token prefix

| Precision | Placement | Native SDPA ms | Single interval ms | Split paged ms |
| --- | --- | ---: | ---: | ---: |
| BF16 | Source | 121.70 | 126.45 | 116.99 |
| BF16 | Dynamic | 122.01 | 137.34 | 135.96 |
| FP32 | Source | 186.29 | 184.71 | 156.15 |
| FP32 | Dynamic | 190.62 | 190.96 | 159.38 |

All three paths generated the same eight greedy tokens on one long prompt. Medians cover four warm trials, including page planning and repacking in the paged paths. Model setup took 198–245 ms and shared prefill took 249–392 ms, excluded along with cache cloning and the first trial. The BF16 native control used an all-valid mask for the [long-cache issue](#paged-cache-and-short-query-attention). Relative L2 errors against native were 0.0146 for BF16 logits and 0.00342 for new cache entries, below 4.1e-7 and 1.3e-7 in FP32. The BF16 dynamic result shows little improvement over the previous algorithm. This one prompt cannot establish a general model speedup.

Two early BF16 runs failed checks, one for repeatability and one for nonfinite values. Those runs did not identify the failing path. A diagnostic rerun tracked each path separately. Masked native, unmasked native, single interval and split paged execution each returned finite, repeatable results in ten trials per placement. The timed reruns also passed. A [follow-up test](#dense-grouped-query-decode) reproduced variability in native grouped attention. The original runs lack enough information to assign both failures to that path.

[Reproduction](validation/round116/README.md) · [Results and diagnostic hashes](evidence/round116/results.json)

### Dense grouped-query decode

The [new path](COMPATIBILITY.md#dense-grouped-query-decode) reads dense grouped KV directly. On the same M5 and PyTorch 2.9.1, the previous adapter passed unequal-head GQA to native SDPA. **52 of 156 calls exceeded the error threshold** in a probe varying storage offsets and allocation order. The affected cases had 14 query heads, two KV heads and 1,025 or 1,032 keys. Adding a boolean mask to native GQA also failed some comparisons. Both MetalPort placements passed all 156 calls each. Maximum relative L2 error against CPU FP64 was 0.001704. Results apply to these inputs and runtime.

#### Qwen with a 1,024-token prefix

| Placement | Native unmasked ms | Native masked ms | Paged with repacking ms | Direct grouped ms |
| --- | ---: | ---: | ---: | ---: |
| Source | 116.85 | 122.94 | 130.82 | **88.69** |
| Dynamic | 116.99 | 122.66 | 134.57 | **90.51** |

Each cell covers eight greedy decode steps, using the median of seven synchronized warm trials. Model setup took 194–195 ms and the shared prefill took 244–247 ms. Setup, prefill, cache cloning and first calls are excluded. The direct path took 26–28% less time than the masked native control. All paths returned the same eight tokens as the FP64 attention reference. Direct and paged logits and new cache entries matched one another exactly. Relative L2 errors against the reference were 0.01238 for logits and 0.00163 for the new cache.

Native unmasked attention in the source comparison varied across allocations. Its first logit error was 0.1660 and later calls measured 0.01265. This control ran outside MetalPort. Both Metal paths were repeatable in both placements. No nonfinite model output recurred, so the original nonfinite result from the [previous round](#parallel-paged-decode) remains unattributed.

#### Same CUDA caller across adapters

MetalPort passed all six FP16 and BF16 cases in each placement. The pinned mpsify and TorchDevice builds each passed two cases. The 1,025-key and 4,096-key cases missed the 0.012 relative L2 threshold under those adapters. The table includes only cases where every adapter passed all ten checks. It measures a single operator using already placed inputs, with nine warm trials per case.

| 2,048 keys, eight query heads and two KV heads | Source ms | Dynamic ms | mpsify ms | TorchDevice ms |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 0.689 | 0.235 | 0.726 | 0.781 |
| FP16 | 0.248 | 0.215 | 0.744 | 0.718 |

[Reproduction](validation/round117/README.md) · [Raw samples and error checks](evidence/round117/results.json)

## Local validation after v0.17

[Round 118 programs](validation/round118/README.md) · [Machine-readable results](evidence/round118/results.json) · [Checklist](CHECKLIST.md#round-118)

The source and unpacked wheel each passed 481 tests on the 32 GB M5 with implicit MPS fallback disabled. The opt-in PyTorch 2.14 queue and allocator checks also passed in all four combinations of build and placement.

### Short grouped queries

Eight attention cases used FP16 and BF16, three to eight query positions, 1,024–4,096 keys, packed and transposed KV, and shared, batch-specific, per-head or absent boolean masks. All five configurations passed ten runs per case against expanded FP64 attention on CPU. The largest relative L2 error for either new placement was 0.001661 or less.

| Median speedup across eight cases | vs v0.17 source | vs mpsify | vs TorchDevice |
| --- | ---: | ---: | ---: |
| Source | 2.63× | 2.05× | 2.02× |
| Dynamic | 2.51× | 1.77× | 1.74× |

Each entry is the median of eight paired latency ratios. Each latency is the median of nine synchronized warm calls on resident inputs. Comparisons use the same caller and input hashes in separate processes. These small kernels are sensitive to dispatch and allocation overhead. Ratios apply only to these cases.

The [optional Transformers backend](COMPATIBILITY.md#short-grouped-queries) ran a cached eight-token suffix through all 24 pretrained Qwen layers after a shared 1,024-token prefill. Each trial starts from a fresh copy of the same cache. Timings include the forward pass and all logits, excluding cache cloning, prefill and setup. Seven warm trials alternate the order. The fixed suffix tests eight predictions in parallel and does not measure autoregressive generation speed.

| BF16 Qwen | Stock SDPA ms | Grouped ms | Latency reduction |
| --- | ---: | ---: | ---: |
| Source run | 20.85 | 19.49 | 6.5% |
| Dynamic run | 19.47 | 18.85 | 3.2% |

All eight next-token choices matched a run using CPU FP64 attention inside the same BF16 model. Grouped relative L2 errors were 0.01323 on logits and 0.000822 on new cache entries. The stock path measured 0.01482 and 0.003582. Outputs repeated exactly within each path. The [separate Llama test](tests/test_hf_attention.py) compares a cached suffix with the full-sequence stock output using two randomly initialized layers.

### Loop coverage

The v0.17 parsers declined all three new callers. The [CUDA source](validation/round118/callers/grid118.py) and [Triton source](validation/round118/callers/tiles118.py) compute the same squared difference plus half the first input. Four sizes cover fewer than 384 CUDA lanes, exact coverage and repeated iterations with tails. Ten rotations per size and placement passed with intact padding and relative L2 below 8.14e-8 against FP64.

| 127 × 4,099 FP32 values | Inline extension ms | CuPy ms | Pitched Triton ms | Native MPS expression ms |
| --- | ---: | ---: | ---: | ---: |
| Source | 0.226 | 0.267 | 0.259 | 0.379 |
| Dynamic | 0.265 | 0.277 | 0.314 | 0.396 |

These are medians of nine warm calls. The extension and native expression allocate results, CuPy writes an offset output and Triton writes pitched rows. The times include those differences.

NVIDIA NVRTC 12.6 compiled 18 exact CUDA device sources for compute 75, 89 and 90, producing 54 checked PTX entry points. Triton 3.5.1 compiled the row kernel for SM75 and SM89. Metal and Triton's CPU interpreter produced identical bytes on four additional dyadic inputs including padding. These checks establish source validity and limited interpreter parity. A [CuPy stream check](validation/round118/raw.py) additionally exercised 30 launches per MPS placement across five grids, including one lane for 65,541 elements. Full output buffers and sentinels matched NumPy byte for byte. No NVIDIA kernel executed here.

The [Liger probe](validation/round118/liger.py) extracted the unchanged `element_mul_kernel` definition. It passed 12 cases in each placement across FP32, FP16 and BF16, with column strides of one, two and three. All 144 calls matched CPU output exactly, including untouched padding. Both competing environments lacked Triton. This checks one kernel in inference mode. It does not establish full Liger or training support.

### Separate checkpoint files

The full Qwen checkpoint was split into two physical files with 145 keys each. The CPU and MPS ranks each opened one shard, cached 12 layers and reproduced eight reference tokens in four trials. Rank-zero warm medians were 206.48 ms in source placement and 215.99 ms in dynamic placement. Tests rejected a disagreeing manifest, a wrong output shape and reuse of a failed stage.

DeepSeek layer 3 ran two prefill positions and one cached position. Each trial made 26 calls to 23 distinct experts including the shared expert. The available file tables contain 23 V3 and 29 R1 entries. The controller selected experts during execution. Routes and cache entries matched the resident run exactly. Output relative L2 stayed below 2.77e-9 against resident MPS and 8.86e-8 against the CPU reference.

| Four warm medians by model and placement | Resident MPS ms | Separate CPU and MPS owners ms |
| --- | ---: | ---: |
| V3 source | 73.40 | 109.72 |
| V3 dynamic | 75.01 | 106.53 |
| R1 source | 74.31 | 97.23 |
| R1 dynamic | 77.21 | 101.54 |

Keep resident weights when they fit. Serial owner routing reduces local weight residency at a latency cost. A three-process test recovered from a callback error and an expert error. Disconnecting one worker during the next call stopped both remaining ranks after about 12 seconds, the configured timeout. Both refused reuse. All processes shared one Mac. Full pretrained DeepSeek generation and independent-device failure tests remain open.

## Round 119 on M5

[Raw results](evidence/round119/results.json) · [Reproduction](validation/round119/README.md) · [Coverage and limits](CHECKLIST.md#round-119)

These are local measurements on one 32 GB M5 with implicit MPS fallback disabled. Source and dynamic refer to the two MetalPort placement modes. Both builds passed 496 tests. The separate PyTorch 2.14 native queue and allocator checks passed in both modes on both trees. Results below report elapsed milliseconds with GPU synchronization. The previous implementation was the local round 118 snapshot.

### Packed experts on M5

The [bounded expert bank](validation/round119/bank.py) retained eight experts at once. It stored **352,407,552 bytes** of FP8 weights and scale grids versus **1,409,286,144 bytes** of expanded FP32 weights. The 74.99% saving applies to the cached expert tensors. The rest of the model and the allocator use additional memory.

| Pretrained layer 3 | Source expanded | Source packed | Dynamic expanded | Dynamic packed |
| --- | ---: | ---: | ---: | ---: |
| V3 warm decode | 28.01 | 18.90 | 29.52 | 19.68 |
| R1 warm decode | 27.49 | 17.98 | 29.30 | 22.48 |
| R1 expert block only | 20.65 | 11.05 | 21.02 | 11.55 |
| V3 first decode after prefill | 508.96 | 294.38 | 529.94 | 303.37 |
| R1 first decode after prefill | 458.45 | 266.01 | 466.12 | 269.87 |

Warm results are medians of nine repeated calls with identical input and no further reads. The first decode includes misses and replacement of earlier experts. Expanded ran first, so filesystem and shader caches can affect the cold results. Routes, read order and cache prefixes agreed. The largest packed versus expanded relative L2 difference was below 4.8 × 10⁻⁸. [The packed path](COMPATIBILITY.md#packed-fp8-inference) is opt-in. These layer calls do not establish full DeepSeek generation speed.

### Sharing one M5

Two MPS processes loaded disjoint files and [routed experts](validation/round119/live.py) via Gloo. For each two-token prefill and one-token decode, 26 calls reached 23 distinct experts including the shared expert. Both checkpoints preserved routing and cache values. Relative output error versus CPU was below 10⁻⁶. The paired single-process controls used resident expanded weights.

| Median of four warm trials | One rank expanded, paired with packed | Two ranks expanded | Two ranks packed |
| --- | ---: | ---: | ---: |
| V3 source | 70.29 | 87.79 | 58.83 |
| V3 dynamic | 71.50 | 89.23 | 61.53 |
| R1 source | 70.52 | 83.13 | 54.74 |
| R1 dynamic | 70.03 | 84.70 | 57.49 |

Packing reduced the two owners' combined expert tensors from 4.05 to 1.01 GB for V3 and from 5.11 to 1.28 GB for R1. Two expanded ranks were slower than one. The packed improvement cannot be attributed to adding a GPU. Setup and checkpoint construction were outside the timing.

The [Qwen pipeline](validation/round119/pipeline.py) loaded 145 keys per rank and matched the eight reference tokens in every generation. Warm medians were 166.74 ms in source and 181.92 ms in dynamic mode. In the [three-process failure test](validation/round119/disconnect.py), surviving ranks recovered from controlled exceptions and refused reuse after an actual peer loss at the configured timeout of about 12 seconds. All processes shared one GPU and used CPU communication. Independent accelerators and network failures remain untested.

### Long-context attention

The [same SDPA caller](validation/round119/compare.py) ran with two precisions and six layouts. All 12 MetalPort cases passed CPU FP64 comparison with worst relative L2 below 0.00171. For each of the ten shared input digests, divide the control's warm median by the MetalPort warm median. The table reports the median of those ten ratios. Each case used nine timed repetitions after the first call.

| Placement | Round 118 | mpsify | TorchDevice |
| --- | ---: | ---: | ---: |
| Source | 2.29× | 2.38× | 2.28× |
| Dynamic | 2.15× | 2.23× | 2.14× |

At 32,768 keys with one query and eight heads, BF16 and FP16 took 1.40 and 1.41 ms in source mode versus 8.27 and 8.39 ms previously. A separate [mixed-mask probe](validation/round119/mixed.py) isolated a native SDPA process crash after placement with BF16 inputs, 4,097 keys and an additive FP32 mask. The current route returned correct values including zeros for a fully blocked row. We excluded both FP32 per-head mask cases from all ratios and assigned no time to failures.

[Shuffled page tables](validation/round119/pages.py) gave bit-identical dense and paged outputs for 4,097, 12,289 and 32,768 keys, both precisions and both placements. The 32,768-key test used two requests and 64 query heads, crossing the 16 MiB partial-buffer limit and reusing it across launches. The corresponding source BF16 medians were 19.45 ms paged and 19.82 ms dense. Paged prefill still has its earlier limit.

[BF16 Qwen](validation/round119/suffix.py) consumed the same eight tokens after copying a shared native 4,096-token prompt cache. Warm forward time fell from **41.28 to 37.71 ms** in source mode and **40.85 to 37.93 ms** in dynamic mode. All eight top predictions matched the FP64 attention reference. Stock SDPA differed at the second position. Logit relative L2 fell from 0.01553 to 0.01361 and new KV error from 0.00306 to 0.00151. This fixed-input check isolates a suffix forward pass. It excludes prefill, model setup and cache copies and cannot predict general generation quality.

### Multi-output CUDA extensions

A [three-result CUDA kernel](validation/round119/multi.py) ran through PyTorch inline bindings and CuPy. The previous implementation rejected both. All four sizes matched the independent arithmetic exactly and preserved padding. Each CuPy case rejected four alias mutations before writing. [Additional binding checks](tests/test_multi_outputs.py) exercised every return permutation with two and four outputs on MPS, plus a mixed single-tensor and vector extension split across two CUDA files. In its quadratic control, MetalPort agreed exactly with CPU double precision rounded to FP32 at 4,097 inputs. The separate MPS square and subtract expression differed at 1,292 inputs in a diagnostic run.

At 1,048,581 FP32 elements, source medians were 0.85 ms for PyTorch inline, 0.85 ms for CuPy and 0.98 ms for three native MPS expressions. Dynamic medians were 0.86, 0.66 and 1.05 ms. Direct offset writes improved CuPy over the intermediate staging implementation at 1.35 and 1.40 ms. Each path rotated order and used nine warm trials. NVRTC 12.6 compiled the three- and four-output device programs for three targets each. No CUDA hardware executed them.

### Compiling Liger softmax

The [unchanged Liger module](validation/round119/rows.py) moved from five review findings to four working forward and backward kernels. The checked row compiler ran 72 calls per placement from width 13 through 131,083. It preserved the corrected derivative for a nearly saturated probability. Worst relative L2 against CPU FP64 was below 1.3 × 10⁻⁷. The two comparison environments lacked Triton, so neither received a timing.

For the widest row, forward plus backward took 0.95 ms source and 1.04 ms dynamic. The intermediate tensor interpreter took 3.90 and 3.38 ms. Native MPS expressions were faster at 0.26 and 0.28 ms but omitted the argmax derivative correction. Staging and interpreter timings are historical development controls. Each median excludes the first of six trials.

Triton 3.5.1 compiled all four original kernel bodies offline for SM89. Its CPU interpreter supplied independent results for four padded shapes. Both MetalPort placements on CPU and MPS preserved padding and agreed within 1.48 × 10⁻⁷ relative L2. Offline compilation and interpreter parity leave device execution, general Triton IR and arbitrary synchronization unverified.

## Round 120 on M5

[Raw results](evidence/round120/results.json) · [Reproduction](validation/round120/README.md) · [Scope](COMPATIBILITY.md#metalport-v019-extensions) · [Checklist](CHECKLIST.md#round-120)

The local tree following v0.18 passed 506 tests from source and the extracted wheel plus four isolated native stream and allocator reruns. Implicit MPS fallback was disabled. Times below are synchronized milliseconds. All processes share one physical GPU.

### Two-rank DeepSeek

The [two-rank test](validation/round120/transformer120.py) runs the original upstream Transformer and its own embedding, projection, expert and logits collectives. Each rank uses the upstream local parameter shapes. A staged Gloo adapter performs synchronous communication through CPU memory.

**End-to-end architecture check.** A reduced four-layer model with 3,875,584 deterministically initialized parameters generated eight tokens for each of two prompts. Both ranks matched all 16 CPU reference predictions and exercised all 24 routed experts across the three MoE layers. Logits and all eight cache tensors agreed within 10⁻⁶ relative L2. Rank zero took 202.24 ms in source mode and 219.09 ms in dynamic mode, medians of three warm generations. The synthetic weights support a control-flow and arithmetic test only.

**Pretrained layer check.** The 7,168-wide V3 and R1 layer 3 tests used actual checkpoint ranges with seeded hidden states. Each rank ran 64 attention heads. The two workers together used 22 routed experts, plus a sharded shared expert. The two demand-loading paths read identical IDs. The packed option reduced total routed expert cache storage from 3,875,536,896 to 969,120,768 bytes, including scales. This excludes shared weights, other layer tensors, allocator overhead and the rest of the model.

| Layer and placement | Expanded warm | Packed warm | Expanded first | Packed first |
| --- | ---: | ---: | ---: | ---: |
| V3 source | 73.57 | 44.09 | 1,284.40 | 797.17 |
| V3 dynamic | 76.42 | 45.53 | 1,285.03 | 725.52 |
| R1 source | 72.83 | 45.77 | 1,330.18 | 721.54 |
| R1 dynamic | 72.48 | 45.62 | 1,198.20 | 712.86 |

Rank-zero times cover a two-token prefill followed by one cached decode. Warm figures are medians of five repetitions after all selected experts were loaded. The first call includes expert cache misses. Checkpoint preparation and the rest of the layer setup were excluded. An eager control ran before the expanded and packed variants, so first calls may benefit from filesystem caching. Routes agreed exactly. The packed outputs differed from the eager reference by less than 3.5 × 10⁻⁹ relative L2. Later full-model tests cover [V3](benchmarks/field/STREAMING.md) and [R1](benchmarks/field/R1.md).

The [three-rank failure probe](validation/round120/failures.py) rejected six incompatible collective calls without writing to the output buffers, then successfully gathered and summed the data. After rank one left the group, the two surviving ranks failed at the configured eight-second timeout, rejected reuse and restored the original PyTorch functions. This covers loopback behavior on one host.

### Scalar device helpers

The v0.18 parser rejected the [normalization example](validation/round120/callers/affine120.py). MetalPort now checks nested scalar device functions before emitting Metal. Five sizes passed through all three launch interfaces with identical output and intact guard regions. The largest measured relative L2 error versus CPU FP64 was below 3.36 × 10⁻⁸.

| 1,048,583 FP32 values | Inline extension | RawKernel | RawModule | Eager MPS expressions |
| --- | ---: | ---: | ---: | ---: |
| Source | 0.339 | 0.305 | 0.297 | 0.632 |
| Dynamic | 0.387 | 0.317 | 0.301 | 0.645 |

Each path used seven warm calls in rotating order. These results compare a fused kernel with a series of arithmetic operations on the same M5. NVRTC compiled two variants for compute capabilities 7.5, 8.9 and 9.0. NVIDIA execution remains unverified.

### Mixed Triton rows

The [residual RMS kernel](validation/round120/callers/norm120.py) adds two rows and normalizes their sum with tiled FP32 reductions. Six shapes from width 13 through 65,539 and five input/output type combinations ran six times each. Both placement modes passed on CPU and Metal. Worst relative L2 versus FP64 was below 0.00160 including final BF16 rounding. All padding remained intact.

Four FP16 cases matched the original Triton 3.5.1 interpreter with zero measured difference. Triton also compiled the FP16, BF16 and FP32 signatures for SM89 offline. The interpreter comparison covers FP16 only. Mixed storage uses the independent arithmetic reference.

### Shared query reads

[Independent KV storage](validation/round120/layouts.py) passed 32 cases in each placement. Four head-major and sequence-major combinations agreed bit for bit, including storage offsets and different key and value widths. Worst relative L2 against FP64 was below 0.00172. The v0.18 fast path declined all 32 shapes. No failing or unmeasured control was assigned a timing.

The [paired sweep](validation/round120/tiles.py) tested 48 combinations in each placement. Reusing KV reads across queries preserved every result bit for bit, including fully hidden rows and excluded NaN values. The default uses 40 combinations. It improved 38 of 40 source cases and 40 of 40 dynamic cases with median paired speedups of **1.41×** and **1.43×**. The eight masked two-query cases were slower as a group at 0.84× and 0.90× and retain separate reads. The sweep informed dispatch selection, so its ratios describe these cases.

A separate [pretrained projection check](validation/round120/mla.py) uses 128 heads, three queries, 2,049 keys, width 192 for Q and K and width 128 for V. The projections and rotary embeddings precede timing. Each row reports the median of seven warm calls in source mode.

| Projection | Explicit MPS | Separate reads | Shared reads |
| --- | ---: | ---: | ---: |
| V3 BF16 | 2.000 | 3.558 | 2.081 |
| V3 FP16 | 1.994 | 2.703 | 1.699 |
| R1 BF16 | 2.084 | 3.982 | 2.024 |
| R1 FP16 | 1.980 | 2.687 | 1.693 |

Shared reads beat separate reads by a median 1.65× in source mode and 1.61× in dynamic mode. Explicit MPS was still faster on V3 BF16 in source mode and both BF16 projections in dynamic mode. The two MetalPort paths agreed exactly and had lower relative L2 error against FP64 than the explicit MPS expressions in these trials.

## Compiler validation on M5

[Round 121](validation/round121/README.md) tested the opt-in compiler on a 10-core M5 GPU with 32 GB of unified memory. All 521 tests passed from source and from the extracted wheel with implicit MPS fallback disabled. The separate opt-in native queue and allocator checks passed in both placements on both trees. [Raw measurements](evidence/round121/results.json) include the previous planner's decisions and the new execution reports.

### CUDA compilation and launch cost

The previous parser accepted mirror and volume rearrangement. The new LLVM path ran all eight programs without a kernel-specific registration. Six timed programs are shown below. Each row uses the largest input of three and the median of five synchronized launches after a warmup. Timings include transactional staging, conflict detection, full output coverage, host checks and commit to an offset output. They exclude input creation, reference calculation and comparison. The compile column measures the first Clang, LLVM and Metal preparation in this process. OS shader caches may be warm.

| Program | Largest case | Compile ms | Checked launch ms | Largest relative L2 across sizes |
| --- | --- | ---: | ---: | ---: |
| Templated polynomial with early exits | 385 × 128 values | 43.0 | 1.625 | 1.55e-7 |
| Indirect gather | 50,435 indices | 21.6 | 1.419 | 0 |
| Shared mirror | 385 groups of 128 | 47.4 | 0.613 | 0 |
| Parallel prefix scan | 770 groups of 64 | 33.9 | 0.781 | 6.99e-8 |
| 3D rearrangement | 16 × 8 × 385 | 22.9 | 0.639 | 0 |
| Integer switch and loop | 49,280 elements × 25 rounds | 22.6 | 1.842 | 0 |

The [two additional programs](validation/round121/atomics.py) tested global histogram atomics and dynamically sized shared storage with 32, 93 and 256 threads per group. Counts, totals and per-bin minima and maxima agreed exactly with NumPy. FP32 weights were small multiples of 0.25 so addition order could not affect the result. The test also checked shared-memory neighbor differences. All 23 negative device and launch checks preserved their destinations, including an invalid histogram update involving four buffers. NVRTC 12.6 compiled the eight sources to 24 PTX programs across three targets. NVIDIA execution, timing and numerical parity remain unmeasured. These small checks measure compatibility cost and cannot establish a speedup over native implementations.

### Real Triton kernels and fused attention

The installed vLLM 0.35.0+cpu DeepSeek V4 vision module supplied three original Triton functions. The [harness](validation/round121/vision.py) launched the kernels directly, bypassing the model wrapper's CUDA platform checks. Square matched exactly. Normalization used an MPS mean between the square and scaling kernels. QK rotary used separate packed input and fed a compiled causal attention operator with a distance penalty. The comparison used 3, 32 and 199 tokens, four heads and width 64.

| Storage | Largest normalization absolute error vs FP32 | Rotary max error vs same storage | Largest attention relative L2 vs FP32 |
| --- | ---: | ---: | ---: |
| FP32 | 9.54e-7 | 0 | 2.67e-7 |
| FP16 | 0.00195 | 0 | 0.000196 |
| BF16 | 0.0167 | 0 | 0.00159 |

The separate 24-case [attention suite](validation/round121/attention.py) included a nonlinear soft cap, head-dependent bias, modulo and window masks, zero-output rows, mixed layouts and different K and V widths. Worst relative L2 was 3.51e-7 for FP32, 0.000210 for FP16 and 0.00166 for BF16. The FX graphs execute in the Metal attention kernel without allocating a full logits tensor. The explicit API traces once. The automatic FlexAttention wrapper traces per call. No end-to-end DeepSeek inference, visual-quality comparison or generation speedup is claimed.

### Cross-interface checks

The [unchanged example](validation/round121/callers/end_to_end.py) ran six LLVM launches and one FX attention operation per invocation. It passed both placements with upstream exports and a wheel run with a local Triton worker. Separate tests verified 36 exact extension results across inline, paired and multi-source bindings. The CuPy scan differed from a sequential NumPy cumulative sum by at most 7.63e-6. Both Triton export modes agreed with each other across nine cases. The runtime loop was exact, while the warp sum of squares differed from the CPU reduction by at most 6.11e-5.


## Compiler extensions on M5

[Reproduce round 122](validation/round122/README.md) · [Measurements and file hashes](evidence/round122/results.json) · [Published baseline](#compiler-validation-on-m5)

The v0.19 compiler rejected three CUDA kernels, seven Triton specializations, one cross-unit device call, one templated CuPy module and one FX capture. The same 13 cases ran in local tests with implicit fallback disabled. Several cases share source. This measures compiler coverage on selected inputs. No NVIDIA GPU ran these tests.

| Path | M5 checks | Result |
| --- | --- | --- |
| CUDA | 23 blocks each at 32, 64, 128 and 512 threads, including all votes for the same bin | Exact histogram and warp sums, six valid election trials, five invalid cases rejected. NVRTC 12.6 produced nine PTX outputs for SM75, SM89 and SM90. |
| Triton | Nine reductions across 2, 4 and 8 warps and six matrix cases with identity and random inputs | Maximum reduction error 6.11e-5 absolute, exact FP32 matrix outputs. One bundled module dispatched all seven exports. Three configurations at each of two sizes yielded six trials and two cache hits. |
| PyTorch host | Two unchanged [KernelBench examples](validation/round113/README.md) and a separate device definition at lengths 1, 17 and 65,549 | Twelve LLVM launches. Addition and the linked expression matched exactly. GELU maximum absolute error was 4.77e-7. Offset output matched the allocated result and preserved guards. The examples previously had dedicated adapters. |
| CuPy | FP16 and FP32 template kernels, then two native queues in both directions | Six exact template runs. Each placement gave 16 correct queue launches, 24 event records and 16 waits on the opt-in 2.14.0 build. |
| FlexAttention | Three GQA length pairs × FP32, FP16 and BF16. CPU PyTorch checked explicit FP32 output and LSE. An explicit reference supplied maxima. | Worst relative L2 output error 0.00301. Maximum absolute errors 0.00611 for LSE and 0.01014 for maximum score. Fully hidden rows had zero outputs and negative-infinite statistics. |
| Cache | Two layouts × two RoPE orders × three dtypes, five appends starting at lengths 254 and 301, causal window 87, softcap 2 and ALiBi | Worst relative L2 output error 0.00175. Key error ≤ 2.39e-7, values exact and LSE error ≤ 9.54e-7. A shared destination page failed before mutation. The gather and rotary stages still allocate intermediates. |

[Two additional regression tests](tests/test_compiler_advanced.py) cover four shuffle modes at width eight across seven lane offsets, plus shared min, max and exchange. The XOR reference follows the [CUDA 12.6 shuffle rules](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#warp-shuffle-functions) for reads from earlier lane groups. The atomic test mixes constant and runtime offsets into the same allocation.

### Matrix timing variability

These timings include checked launches, output validation and synchronization. Each run alternated the execution order, discarded a warmup pair and measured 12 pairs. Ratios divide median shuffle time by median native time. A value above one favors native instructions. All paired outputs matched exactly on the tested data.

| FP16 square tile | Products | Run 1 | Run 2 | Run 3 | Run 3 shuffle / native ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 × 16 | 128 | 0.97× | 0.98× | 0.98× | 0.802 / 0.815 |
| 16 × 16 | 4,096 | 1.09× | 0.69× | 1.00× | 1.110 / 1.112 |
| 32 × 32 | 128 | 0.99× | 2.64× | 1.04× | 0.725 / 0.698 |
| 32 × 32 | 4,096 | 1.33× | 0.54× | 1.36× | 4.683 / 3.432 |

The ranking reversed across runs. Shuffles remain the default. A separate [selection check](metalport/compiler/launch.py) during run 3 chose native matrix instructions only for the largest workload. Each decision was reused on a second launch. The first two measurements predate automatic selection and compare the two implementations directly. These are microbenchmarks with no basis for an end-to-end model speedup claim.

## Compiler transfer and direct cache reads

[Reproduce round 123](validation/round123/README.md) · [Timings and hashes](evidence/round123/results.json) · [Tagged v0.20 baseline](https://github.com/Reasonic/MetalPort/tree/v0.20)

On the 10-core M5 with 32 GB, both builds passed 550 tests with implicit MPS fallback disabled. The [combined script](validation/round123/callers/pipeline.py) passed in source and dynamic placement from the checkout and wheel. Each run made four LLVM launches, one indexed FX attention call and one DLPack round trip. The [baseline comparison](validation/round123/before.py) isolated 13 failures in the previous compiler. Four were specializations of one Triton function. Two were static methods in the same upstream file.

| Scope | Inputs and checks | M5 result |
| --- | --- | --- |
| CUDA | 364 warps with sparse, full and empty votes across 32–512 threads per block | Exact ranks, elected values, masks and split shuffles. Both invalid masks left the output intact. NVRTC 12.6 compiled three kernels for three targets. NVIDIA execution remains untested. |
| Triton products | 16 rectangular cases and 24 runtime-loop cases. FP16 and BF16 with FP32 accumulation, one and four warps, dimensions through 127 × 257 × 241 for the masked loops | All 40 matched CPU FP32 products exactly on these inputs. The final 16 selection trials found no consistent native-matrix win. |
| vLLM DeepSeek V4 | Two static normalization methods in the [original MTP module](validation/round123/mtp.py), 1 or 23 tokens, hidden sizes 113, 512 and 1,024, three dtypes and 64-bit positions | 36 launches and 54 output checks. Worst relative L2 error 5.39 × 10⁻⁶. This covers the kernels independently of the serving stack and model weights. |
| Extension loading | Two projects in FP32 and FP16, sizes 1, 127, 129 and 65,539. One uses nested headers and two build constants. The other returns two tensors. | 16 exact launches per placement. Both rejected unsupported input conditions. |
| CuPy | Four sizes through 40,003 elements per placement, including a nonzero input offset | Exact outputs with no host tensor transfers recorded by the adapter. The exported tensor shared storage. Explicit copies were independent. Six invalid cases were rejected per placement. |
| Attention modifiers | Nine length and dtype combinations with a document mask, floor division, modulo and indirect lookup | Worst relative L2 error 0.001691. Six invalid lookup cases were rejected. Restoring valid tables restored the original output. |

### KV-cache timing on M5

[The benchmark](validation/round123/pages.py) uses a single FP16 request with three queries, eight query heads, two KV heads, width 64 and shuffled 256-token pages. It requests LSE, causal alignment, ALiBi and softcap. Appends include rotary preprocessing. Medians cover ten synchronized public calls after two warmups. The runs used separate processes in the order shown. Each repeats the same prefix length to measure a fixed shape. Timings exclude project startup and cold compilation.

| Existing keys | Appended | v0.20 ms | Local source ms | Local wheel ms |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 5 | 2.350 | 1.291 | 1.700 |
| 251 | 0 | 1.525 | 0.652 | 0.636 |
| 254 | 5 | 1.778 | 0.802 | 0.821 |
| 4,094 | 5 | 2.449 | 1.036 | 1.030 |
| 16,382 | 5 | 3.071 | 1.773 | 1.715 |
| 32,768 | 0 | 4.068 | 2.502 | 2.391 |

The median of the six baseline-to-local ratios was **2.02× for source and 1.98× for the wheel**. Both builds matched the baseline exactly for output, LSE and all key and value cache elements in each case. At 32,768 keys the old gather materialized 16 MiB of logical K and V data per call. Direct reads avoid that allocation. The new implementation also reuses the score plan across sequence lengths and combines query and key rotation. The comparison measures those changes together. Physical writes still occur separately after validation. Performance on full-model generation remains unmeasured.
