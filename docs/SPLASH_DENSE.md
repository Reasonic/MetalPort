# Where Splash saves projection work

[Inference comparison](../benchmarks/comparison/INFERENCE.md) · [Inferrax analysis](INFERRAX_DENSE.md) · [MetalPort layer timings](../validation/rust_layer/README.md)

This review follows [Splash 1.9.1](https://github.com/incoai/splash/tree/1.9.1), the release in our archived M5 tests. No Splash implementation was imported, and no draft model was used in the new study. The paths below are available in the release. Without a dispatch trace we cannot assign a specific fraction of a request to any of them.

## The highest-value difference for Q5_K

Our packed b13044 prompt kernel decodes adjacent Q5_K groups together. It shares a weight tile across 128 threads, synchronizing the threadgroup around reuse of that storage. Adding a second buffer alone [saved only 0.3% on large Q5](QWEN4_METALPORT.md#kernel-checks).

Splash's [GGUF prefill loop](https://github.com/incoai/splash/blob/1.9.1/runtime/metal/kernels/shared/gguf_linear.metal#L82-L131) provides a different way to divide the work. Each SIMD group can prepare its own strip of output columns and multiply it without waiting for other groups at each input step. The groups still coordinate at the final store. This can reduce barrier stalls, at the cost of less sharing. The [planner](https://github.com/incoai/splash/blob/1.9.1/runtime/ops/KernelSelection.cpp#L524-L564) estimates whether the format will saturate memory bandwidth and changes tile traversal. For eligible wider formats it can also share a staging area. The shared-stage rule explicitly excludes sub-eight-bit weights.

**First MetalPort experiment.** Give each SIMD group its own output strip on the large Q5_K prompt path. Preserve the packed weight bytes, paired decoding of adjacent 32-element groups, original arithmetic and accumulation order. Compare against the current kernel, including any final store synchronization. Measure compiler register use, memory traffic and time at 512 and 2,048 tokens. Check edge tiles and compare every FP32 output. Fall back if a device cannot use the same math or tile layout.

### M5 Max screen

The [independent strip experiment](../validation/gguf/build_q5_strips.py) kept the same host launch, packed weights, input order and paired Q5_K decoder. Each of the four SIMD groups used its own 16-row section of scratch memory and accumulated a 128-token strip. Full tiles on large prompts used SIMD-group barriers inside the loop. Partial tiles retained the original path.

One matched Qwen4-35B-A3B pair per length against `neighborPlan2` passed the token, retained-score and work checks. Prompt time rose from 4.888 to 5.769 seconds at 16K and from 9.977 to 11.115 seconds at 32K. The [whole requests](M5_MAX_TRIALS.md#short-experiments) took **7.12% and 6.47% longer**. The runner deferred this change after 75 seconds including compilation. The test changed both synchronization and the tensor operation's shape. It cannot isolate the cost of barriers or attribute a gain to another engine.

## Other techniques worth testing independently

| Technique | Evidence in 1.9.1 | Application to MetalPort |
| --- | --- | --- |
| Select the work partition by expected bandwidth, output grid and chip | [Selector](https://github.com/incoai/splash/blob/1.9.1/runtime/ops/KernelSelection.cpp#L85-L188) and [device profiles](https://github.com/incoai/splash/blob/1.9.1/runtime/ops/KernelCalibration.hpp#L664-L709) | Calibrate on each GPU family. Split a dot product across groups only if the unsplit grid leaves cores idle. Enforce deterministic reductions. |
| Decode into registers on short batches | [Matrix kernels](https://github.com/incoai/splash/blob/1.9.1/runtime/metal/kernels/decode/linear_gguf_matrix.metal#L1-L44) | Test small verification widths independently of long-prompt tiling. Watch register spills and changed reduction order. |
| Group projections that read the same activation | [QKV and gate plans](https://github.com/incoai/splash/blob/1.9.1/runtime/ops/LinearGguf.cpp#L91-L197) | Schedule the most expensive segments first in fused decode. Batch compatible prompt segments by format. Already-concatenated QKV weights cannot benefit from another merge. |
| Finish adjacent math during the output store | [Output handling](https://github.com/incoai/splash/blob/1.9.1/runtime/ops/LinearGguf.cpp#L60-L90) | Fuse a residual add or a gate product only when no other consumer needs the intermediate and all rounding points match. |

The [Inferrax 128-token tile](INFERRAX_DENSE.md) emphasizes reuse across tokens. Independent SIMD groups emphasize fewer waits. Profile these separately before combining them.

## Archived same-M5 context

First nonempty streamed text, median of three warm requests after one full warmup. Same original GGUF shards, prompt IDs and 192-token limits. Both Splash modes logged BF16 activations. The prior Splash runs included speculative decoding, while the old MetalPort server generated directly. Only the KV format changed between Splash columns. Answers differed. This is an engine-level observation, with no isolated dense-kernel speedup implied.

| Prompt | MetalPort FP16 KV | Splash INT8 KV | Splash BF16 KV |
| --- | ---: | ---: | ---: |
| Orders, 16,384 tokens | 19.14 s | 9.83 s | 10.46 s |
| Code, 32,768 tokens | 39.27 s | 20.78 s | 21.29 s |

The difference between Splash's two cache choices was 0.63 s and 0.51 s. Most of the observed gap remained with BF16 KV. The measurements do not separate matrix kernels, attention, expert loading, recurrent operations or framework overhead. [Archived numbers and prompt hashes](../evidence/engine/splash-prefill-m5.json)
