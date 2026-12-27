# Reducing dense projection time on the base M5

**First try decoding packed Q5_K weights directly into the matrix unit’s input registers. Give four-token verification a separate kernel that shares the packed block without holding four full dot products live at once.** Test those changes separately before combining them. The shared target is the 2,048 → 12,288 query, key, value and gate projection used in 30 layers.

The M5 already uses accelerated matrix multiplication for long prompts. The open question is how much of the cost of feeding it we can remove. The weight scan below rules out one tempting compression shortcut. This research used existing M5 timings, new CPU measurements of checkpoint contents and published work. No new GPU timings, default changes or new weight conversions.

## The decision in numbers

[Measured request pairs](../evidence/engine/dense-expert-m5.json) · [Sampled GPU graphs](../evidence/engine/dense-expert-profile.json) · [Calculated budgets](../evidence/engine/dense-budget.json) · [Recalculate](../validation/gguf/dense_budget.py)

Qwen4-35B-A3B UD-IQ4_XS on the 10-core M5 with 32 GB. The request baseline is the unchanged control of the paired Q5/Q6 trial, with five fresh prompts per length, 1,024 greedy outputs, depth-three MTP, a draft shortlist of 65,536 rows and full target verification. The engine times 1,023 tokens after the first output. The GGUF and affine Q4 packs use different layouts.

| Measurement or scenario | 16K orders | 32K code |
|---|---:|---:|
| Measured worker time, excluding load | 36.57 s | 62.20 s |
| Measured prompt / generated tokens per second | 872 / 57.83 | 810 / 46.92 |
| Dense share of sampled prompt GPU time, including adjacent work | 31.2% | 31.3% |
| Standalone matrix multiplies in those samples | 27.1% | 27.2% |
| Dense share of sampled four-token verification GPU time | 56.1% | 55.7% |
| Standalone matrix multiplies in those samples | 48.0% | 47.9% |
| **If all dense prompt and target-verification intervals took half the time** | **1,033 / 76.0** | **960 / 61.6** |
| If all dense prompt intervals cost zero, prompt tokens/s | 1,267 | 1,180 |
| Approximate time equivalent to the 3% request gate | 1.10 s | 1.87 s |

These last three rows are planning scenarios. The model assumes the sampled fraction of a phase scales with that phase's uninstrumented duration. For a fractional time cut *r* on share *f*, prompt rate scales by 1/(1 − fr). For generation, subtract only *r × f × target time* from decode time, leaving draft, replay and other work fixed. Prompt and verification graphs were sampled separately with split command buffers, which can change scheduling. The traces attribute a fused interval to the first operation. The model ignores interactions, setup, tails, overlaps and changes in acceptance. It cannot predict a release result.

**1,600 prompt and 90 generated tokens/s require more than dense work.** At 16K, holding other work constant, the 90-token/s target would take a 75% reduction in target dense intervals. At 32K the corresponding figure is roughly 100%. After dense projections, the biggest prompt opportunities are routed experts and attention, with recurrent updates and stream operations also material. During generation, reduce the number of full target calls per accepted token while counting draft and replay costs.

## Which products deserve engineering time?

The following rows use the 16K control trace. Prompt graphs contain 2,048 tokens. Verification graphs contain four. The reported milliseconds are totals across matching operations in a sampled graph. The 32K trace has the same leading shapes. Q8 output includes both attention and recurrent projections.

| Target shape | Matrices | Packed MB per pass | Prompt ms | Verify ms | Logical GB/s in verification |
|---|---:|---:|---:|---:|---:|
| Q5_K 2,048 → 12,288 | 30 | 519.0 | 260.25 | 10.26 | 50.6 |
| Q8_0 4,096 → 2,048 | 40 | 356.5 | 116.75 | 3.38 | 105.6 |
| Q6_K 256 → 8,192 with stream gates | 80 | 137.6 | 94.84 | 4.26 | 32.3 |
| Q8_0 8,192 → 260 | 80 | 181.0 | 81.88 | 1.97 | 91.7 |
| Q6_K 2,048 → 248,320 target vocabulary | 1 | 417.2 | Outside sampled blocks | 4.30 | 96.9 |

Logical GB/s divides one copy of each matching weight tensor by its attributed time. The [M5 specification](https://support.apple.com/en-ie/125405) lists 153 GB/s of shared memory bandwidth. Actual traffic includes cache hits, repeated loads, inputs, writes and other work. The logical rate is a screening hint and cannot establish bandwidth utilization. In particular the Q6 gate includes nonlinear and stream work. Compare against a matched streaming read before assigning a cause.

The Q5 matrix family alone has about 2.11 s of prompt and 2.94 s of verification exposure at 16K, and 4.60 s and 3.61 s at 32K under the planning assumptions above. That makes its required time cut across both phases about **22–23%** to clear 3% overall. A prompt-only change would need about 52% at 16K. Verification alone would need about 52% at 32K. A hypothetical **30% prompt cut plus 25% verification cut** on this family saves roughly **1.37 s and 2.28 s**. These are experiment targets, with no evidence yet that either cut is attainable.

### Why the recent 2–4× wins do not transfer directly

The [DeepSeek FP8 kernel](../validation/fp8_reuse/README.md) and [affine Q4 kernel](../validation/affine_reuse/README.md) began with one output row and one vector per SIMD group. They benefit greatly from sharing decoded weights across four vectors. The GGUF prompt kernel already reuses weights over a much wider tile. Its hot weights are 5-bit with block scales and minima. The 2.52× result is relative to our FP32 single-vector control. In the separate native BF16 MLX test, prejoining QKV and Z gave only 1.00–1.02× at 2,048 tokens. Switching those baselines would confound dtype, reduction order and format.

## Ranked experiments

### 1. Feed Q5 tiles through registers on long prompts

**High leverage, medium confidence.** [Apple’s M5 TensorOps talk](https://developer.apple.com/videos/play/tech-talks/111432/) dates cooperative matrix inputs to macOS 26.3. This Mac runs 26.6.2. [Apple’s quantized kernel session](https://developer.apple.com/videos/play/wwdc2026/330/?time=414) describes custom unpacking into cooperative tensors so the matrix operand avoids a write and reload through threadgroup memory. The [MPP programming guide, section 3.1](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf#page=10) explains how the matrix implementation assigns elements to threads. This makes it necessary to probe the precise operand layout and compiler combination on this machine.

- The [existing Q5 path](../metalport/gguf/dense_pair.metal) decodes two sets of 32 values, writes them to shared memory between barriers and passes that tile to TensorOps. The [tile builder](../metalport/gguf/build_tiles_v8.py) specializes the offsets. With 2,048 input features there are 32 such 64-wide steps, each with two explicit barriers. The address space here is on-chip memory.
- Keep the existing tile dimensions, full number of cooperating SIMD groups, compressed GGUF bytes, weight rounding point, activation dtype, K order and FP32 accumulation. First compile an isolated probe that constructs a cooperative **source** tensor for the decoded weight tile. Confirm that it supports this orientation, shape and mixed input arithmetic. Fall back for incompatible devices or compilers.
- Compare the control, a cooperative input fed from the existing shared tile, then a directly decoded cooperative input. This isolates data movement from changes in matrix implementation. Only remove synchronization protecting staging once the corresponding shared dependency is gone. Separately test a periodic barrier for cache locality.
- Check register spills, execution occupancy and time lost moving data between lanes. A register input that duplicates unpack work across SIMD groups can lose. If direct filling is unavailable, retain the control and move on to the verification test. A native integer-4 tensor cannot express the original Q5_K codes and affine metadata by itself.

The failed [single-SIMD strip and four-plane tests](DENSE_EXPERT_TRIALS.md) simultaneously changed activation reuse, tile shape or scratch size. Neither isolates this experiment. The [BaseRT M5 paper](https://arxiv.org/html/2607.19438v1) also separates long matrix work from narrow decode. Its reported gains use other weights, software and baselines.

### 2. Reuse the packed block across four verification tokens

**High leverage, medium confidence.** Four-token graphs covered 304 of 306 and 371 of 373 target calls. One complete read of all 30 Q5 matrices is 519 MB. The same block can service all four columns if work stays local. The earlier [lane layout search](COMPONENT_PROFILE.md) found that simply widening a two-column accumulator hurt the large shape. The [pair trial](DENSE_EXPERT_TRIALS.md) improved end-to-end time only 0.94% and 1.64%.

Try two independent two-token consumers sharing a **compressed** row panel. A producer loads aligned packed words and decodes shared scale metadata once. Both consumers keep the existing reductions. Compare two consumers independently reading the same L1-resident block against publishing the compressed panel once through threadgroup memory. Track synchronization and extra loads. No FP16 weight cache. If software staging loses, test retaining only the packed high bits and header while streaming the low words. Compare each to the best two-column implementation and to the unchanged backend.

[Marlin](https://arxiv.org/html/2408.11743v1) and [TC-FPx](https://arxiv.org/abs/2401.14112) motivate arranging irregular packed fields for the consuming lanes and overlapping unpack with compute. Their CUDA mechanisms and speedups cannot be assumed on Apple hardware. A [cross-platform evaluation](https://arxiv.org/abs/2610.31479) reports large dependence on workload and device. Preserve the existing summation order when changing lane assignments. Avoid transferring an NVIDIA asynchronous-copy design wholesale.

### 3. Keep a wider projection near its next consumer

**Medium leverage, medium confidence.** The Q6 256 → 8,192 gate already combines projection, sigmoid and weighted stream mixing in [one kernel](../metalport/gguf/gated_projection.metal). It still stores each projected tile to shared scratch before the sigmoid. Test the same elementwise function on the cooperative accumulator, then combine the four streams in their current order. Audit exactly which function and rounding are used. Do not count all 94.84 ms as removable.

Separately inspect the Q5 QKV/gate output’s consumers. For live, disjoint slices with a single immediate user, write the exact final layout or feed the existing causal convolution with the right layout. Preserve convolution history across tile boundaries, speculative rollback, partial prompts and all other live views. Confirm that a copy disappears in the trace. Earlier [projection, normalization and convolution fusion](QWEN4_FUSION.md) delivered measurable prompt gains. The [shared-input experiment](SHARED_PROJECTIONS.md) also shows why fusing dispatches alone can have limited value.

### 4. Select a tile order by shape and working set

**Lower expected impact, low engineering cost.** Test small rectangular clusters and bounded Morton traversal against the current activation-first traversal. Compare complete tiles and tails independently. Keep arithmetic and tile size fixed. Use the original traversal for very small grids. [Apple's M5 guidance](https://developer.apple.com/videos/play/tech-talks/111432/) explains why adjacent threadgroups should share both operands and how synchronization cadence affects cache locality. Prior [tile changes](QWEN4_TILES.md) gained only 0.7–1.0% on whole prompts and the [106-variant search](PROJECTION_SEARCH.md) missed the release gate. Run this only as a cheap isolated screen.

For the Q8 8,192 → 260 projection, inspect the actual dispatch for a small tail. If a whole 64-row tile is doing four useful rows, compare a separate four-row final path to the original single launch. Extra launch cost can wipe out a small win. The prior [streamed Q8 trial](DENSE_PANELS.md) saved only 0.8% on this particular shape.

### 5. Eliminate whole passes when the workload permits

**High upside, depends on request history or acceptance.** Reuse the existing exact prompt state for identical prefixes, keyed by token IDs, position, checkpoint, adapter, cache layout and runtime settings. Count cache hits separately from fresh benchmarks. For generation, learn a policy from measured verification time by width, accepted tokens, draft cost, rollback and replay time. Minimize milliseconds per committed token. The idea is supported by [dynamic speculation work](https://arxiv.org/abs/2405.04304) and [large-vocabulary draft research](https://arxiv.org/abs/2510.13847). The target still evaluates the full vocabulary. A policy changing proposal work needs its own controlled experiment and cannot satisfy a fixed-work kernel gate by doing less work.

This option can save matrix multiplications across every layer when profitable. The current MTP plugin is model-specific. Other models should use the same controller with their own eligible proposal mechanism. Do not assume a predictor exists, change the target precision or substitute shortlist scores for retained full-vocabulary FP32 scores.

## New CPU study of lossless compression

[Aggregate counts](../evidence/engine/q5-dense-audit.json) · [Audit script](../validation/gguf/q5_dense_audit.py) · [Tests](../tests/test_q5_dense_audit.py)

Could we store four low bits per weight and cheaply reconstruct the fifth? I scanned all 30 matching matrices in the local GGUF. The 2,949,120 blocks contained **754,974,720 codes**. Preserve the original 16-byte scale/minimum header and all 128 bytes of low nibbles per block. Predict codes in the range 8–23 from the low nibble, then store exact exceptions to that predicted high bit. This is the best fixed high-bit prediction for every low nibble in the observed global histogram. The bitplane reconstructed exactly on every block. A separate check with 8,388,608 synthetic codes, unit scale and zero bias matched the GGUF library’s independent decoder for both histograms.

| Storage scheme | Bytes | Change |
|---|---:|---:|
| Original Q5_K | 519,045,120 | Baseline |
| One-byte count, byte positions or full mask | 541,824,037 | +4.39% |
| Two-bit selector, five-bit positions for 1–2 exceptions, otherwise mask | 524,456,822 | +1.04% |

There were **229,147,456 exceptions (30.35%)**. All 23,592,960 groups of 32 contained at least one. The candidate sizes are calculated from exact counts before directory, alignment and random-access costs. Neither scheme warrants a GPU implementation. Other predictors could use neighboring weights or metadata. These measurements rule out only the two schemes tested.

[FLUTE](https://arxiv.org/abs/2407.10960) gives useful ideas about reducing unpack work through offline layout changes. A separate full layout would cost another 495 MiB for this family, and our [predecoded panels](DENSE_PANELS.md) already lost despite reuse. Revisit only if profiling identifies unpack instructions as the limiting factor and the layout can replace a resident copy. Approximate pruning, alternate quantization, activation rounding and reassociation of reductions are outside the exact-output objective.

## How to decide on the next idle GPU window

1. Establish a repeatable read-only packed stream, unpack with a checked checksum, matrix-only control and full kernel per hot shape. Use both a working set larger than cache and naturally reused weights. Measure these as different controls since their runtimes are not additive. Capture [GPU counters](https://developer.apple.com/documentation/xcode/optimizing-gpu-performance) if available. This session has the Command Line Tools selected, so full Xcode profiling availability remains unverified.
2. Test the two high-leverage changes separately, then combine only independently useful variants. Include 1, 2, 3, 4, 5, 8, 2,044 and 2,048 vectors where applicable, partial final rows, irregular leading dimensions and safe fallback. Check each output byte against the existing path before timing. Keep setup, compilation, scratch bytes and peak resident memory visible.
3. Reprofile the unchanged and candidate graphs. Check that relevant dispatches actually ran. Compare isolated results against the approximate time budgets above. Stop a losing approach before expanding the grid search.
4. Use the existing guarded runner and release criteria. At least five alternating fresh pairs at each length, all 1,024 outputs, same proposal work, exact IDs, text and retained scores. Require ≥3% median paired total savings, above twice median absolute deviation, with a majority of wins at both lengths. Independent Qwen2.5, Qwen3.5 and SmolLM2 tasks and all seven forced rollbacks must pass. Keep existing fallbacks and manual holds.

### Reproduce the CPU work

From the repository root with the pinned GGUF Python package available, supply the two original UD-IQ4_XS shards. The first command uses only the saved JSON measurements.

```sh
python -m validation.gguf.dense_budget
python -m validation.gguf.q5_dense_audit "$SHARD1" "$SHARD2"
python -m unittest discover -s tests -p test_q5_dense_audit.py
```
