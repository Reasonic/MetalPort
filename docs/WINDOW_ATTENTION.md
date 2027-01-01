# Optional window attention for prompts

**Superseded on 27 December 2026.** The optional build in [M5_MAX_FINAL.md](M5_MAX_FINAL.md) contains a faster version of this kernel.

**Off by default and not bit-exact.** Builder: [build_window_attention.py](../validation/gguf/build_window_attention.py). `windowAttention` builds on `exactStack`, `windowInt8` on [`int8Stored`](INT8_PROMPT.md). Exact builds are unchanged. Never compare these with score hashes or pool their timings with exact results.

## Idea

In Qwen4's ten sparse attention layers every token picks about 2,050 cache rows. The reference kernel reads those rows separately for each token, about 8.6 GB per layer and 2,048-token chunk (calculated). [Counting real selections](../validation/gguf/sparse_overlap.cpp) showed that four neighbouring tokens need only about half as many distinct rows in total: 1.9 times fewer reads at 16K, 2.0 at 32K.

The mode takes four tokens and the eight heads that share keys, lists every row any of them picked, and multiplies the group on the M5's matrix hardware. A mask keeps each token to its own rows. Keys, values and rounded queries are the same as in the reference. Sums run in a different order and probabilities round to half precision, as in stock llama.cpp's dense tensor kernel.

It applies to shapes, not model names: FP16 cache, head size 256, eight heads per key head, at least 256 tokens in a multiple of eight, and a selection limit of 1,024 rows or more. Everything else, including verification and GPUs without matrix hardware, keeps the reference kernel. It needs about 16 MB of extra scratch space (calculated).

## Speed, rented M5 Max, 27 December 2026

Prompt time after a 4,096-token warmup, median of three full requests in rotating order. Repeats agreed within 0.2%.

| Build | 16K prompt | 32K prompt |
|---|---:|---:|
| `exactStack` | 4,657 ms · 3,518 tokens/s | 9,526 ms · 3,440 tokens/s |
| `windowAttention` | 4,386 ms · 3,736 tokens/s, 5.8% less | 8,995 ms · 3,643 tokens/s, 5.6% less |
| `windowInt8` | **3,996 ms · 4,101 tokens/s, 14.2% less** | **8,242 ms · 3,976 tokens/s, 13.5% less** |

The prompt saving is 2.5% (16K) and 3.1% (32K) of the exact request for `windowAttention`, and 6.2% and 7.6% for `windowInt8`. The generated text differs, which changes how many drafts succeed, so total times are not a fair comparison.

## Answer quality

Against `exactStack` on public llama.cpp documentation and source. The long test scores the second half of one 16,384-token window. The short test uses three 4,096-token windows.

| Text and window | Build | KL divergence, mean | Same top choice | Change in log perplexity |
|---|---|---:|---:|---:|
| Documentation, 16K | `windowAttention` | 0.006 | 97.9% | +0.02% ± 0.19% |
| Documentation, 16K | `windowInt8` | 0.019 | 96.3% | -0.30% ± 0.28% |
| Code, 16K | `windowAttention` | 0.002 | 99.1% | +0.15% ± 0.09% |
| Code, 16K | `windowInt8` | 0.006 | 98.4% | +0.04% ± 0.16% |
| Documentation, 4K | `windowAttention` | 0.009 | 97.4% | -0.05% ± 0.24% |
| Documentation, 4K | `windowInt8` | 0.027 | 95.5% | +0.03% ± 0.41% |
| Code, 4K | `windowAttention` | 0.002 | 99.2% | +0.07% ± 0.16% |
| Code, 4K | `windowInt8` | 0.010 | 98.3% | +0.07% ± 0.24% |

**How to read these numbers (added 27 December).** Changing the rounding of a single FP32 step already gives KL 0.0083 on documentation and 0.0021 on code at 4K, and 0.0056 and 0.0017 at 16K. `windowAttention` sits at that floor. `windowInt8` is about three to five times above it. The +0.15% on 16K code is therefore not evidence of a loss. A larger test over 73,728 tokens of plain text gave a perplexity change of -0.015% ± 0.033% for `windowAttention` and -0.018% ± 0.138% for `windowInt8`: no measurable loss for either on this model. On answers inside chats, today's whole fast mode shows a small but real loss on an M5: [the measurements](NATIVE_ENGINE.md#accuracy-in-chats).

All three builds answered 28 of 28 lookup questions correctly at about 8,000 tokens. Not tested: long reasoning, recall at 32K, other models and other GPUs.

[The operation check](../validation/gguf/window_attention_check.cpp) compares ten synthetic cases with the reference, including biased masks, tokens with no rows and sharp scores. Relative error is at most 0.00021. Unsupported shapes are byte-identical. Fifteen further hard cases also passed, with a worst row error of 0.0004. One known difference: queries that overflow give NaN in the reference and finite numbers here.

**That check caught a serious bug.** When a row list did not end on a tile boundary, the kernel kept reading leftover zeros and counted cache row 0 repeatedly. Timing looked normal and the speed probe missed it, because it sampled 16 outputs. Always compare every output.

## What did not work

- **Exact sharing.** Reproducing the reference bit for bit needs each token's own summation order, so values cannot be summed for several tokens at once. Sharing only the scoring reads was estimated at about 1% of a request and not built.
- **Stock dense tensor kernel** ([probe](../validation/gguf/build_dense_probe.py)): faster for the first three chunks, then slower as the cache grows. 4.7% slower over 16K.
- **Windows of 2 and 8 tokens:** 0.9% and 3.2% slower than 4 over a 16K prompt.
- **Rows loaded straight into matrix registers:** 2.5 to 5 times slower than going through threadgroup memory.
- **Smaller tiles, fewer SIMD groups, or loading the next rows during the multiply:** slower. See [the probe](../validation/gguf/sparse_tensor_probe.mm).
