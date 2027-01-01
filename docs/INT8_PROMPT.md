# Optional INT8 prompt mode

**Superseded on 27 December 2026.** Use the optional build in [M5_MAX_FINAL.md](M5_MAX_FINAL.md). It repairs the stale copy and the missing memory check described here. INT8 prompts are recommended for Qwen4 only.

**Off by default and not exact.** Builder: [build_int8_prompt.py](../validation/gguf/build_int8_prompt.py), mode `int8Stored`. It is a separate Metal library on top of `exactStack`. Exact builds are unchanged. Never compare it with score hashes or pool its timings with exact results.

**Known faults, found 27 December. Fix before wider use:**

- If the model weights change after first use, the rounded copy goes stale and wrong results follow.
- Nothing checks free memory before the copy is made. It is about 1.3 GB here, but could reach 2 to 2.5 times the weight file on some dense models (calculated).

**Recommend it per tested model only.** On plain texts, with the build of 27 December 2026, Qwen4-35B-A3B showed no measurable perplexity loss over 73,728 tokens (-0.018% ± 0.138% for INT8 with window attention). On answers inside chats, today's whole fast mode shows a small but real loss on an M5: [the measurements](NATIVE_ENGINE.md#accuracy-in-chats). Qwen3.5-0.8B got measurably worse: +0.63% ± 0.08%.

## What it does

The M5 Max multiplies two INT8 inputs faster than half-precision weights with FP32 activations. For large prompt batches the mode rounds each token to INT8 with one scale, rounds the weights to INT8 with one scale per row, sums as INT32 and scales the result back. It covers 81 of the largest Q5_K and Q8_0 projections per prompt chunk in Qwen4-35B-A3B. Selection uses shapes and types, not model names. Batches under 1,024 tokens, verification, experts, attention and all other projections stay exact.

Weights are rounded on first use and kept, about 1.3 GB extra for this model (calculated from tensor sizes, not measured). `int8Dense` needs no extra copy but saves less.

## Speed, rented M5 Max, 27 December 2026

Prompt time after a 4,096-token warmup, median of three runs in rotating order. Repeats agreed within 0.3%.

| Build | 16K prompt | 32K prompt |
|---|---:|---:|
| `exactStack` | 4,657 ms · 3,518 tokens/s | 9,520 ms · 3,442 tokens/s |
| `int8Dense` | 4,366 ms, 6.2% less | 8,954 ms, 5.9% less |
| `int8Stored` | **4,257 ms · 3,848 tokens/s, 8.6% less** | **8,732 ms · 3,753 tokens/s, 8.3% less** |

Generation is not made faster by design. The generated text differs from the exact build after 10 to 77 tokens, which changes how many drafts succeed, so whole-request times are not a fair comparison. The prompt saving alone is 3.7% of the exact request at 16K and 4.6% at 32K with 1,024 output tokens. The first request also pays for rounding the weights. That cost has not been timed separately.

## Answer quality

Compared with `exactStack` on public llama.cpp documentation and source text, 4,096-token windows, 6,144 scored tokens each:

| Text | KL divergence, mean | Same top choice | Change in log perplexity |
|---|---:|---:|---:|
| Documentation | 0.028 | 95.1% | -0.1% ± 0.4% |
| Source code | 0.009 | 98.1% | +0.1% ± 0.2% |

`exactStack` compared with itself gives zero KL and 100%. Perplexity did not change measurably, but individual token choices do.

- **Lookup questions:** 28 of 28 correct for both builds. Each asked for one value among 330 random records, about 8,000 tokens. 16 of 28 replies were word for word identical. These are easy questions, so this rules out gross damage, not small losses.
- **Orders prompt:** different wording, same correct rule for the amounts (`137 × id mod 9973`), checked by reading one reply.
- **Not tested:** long reasoning, 32K recall, other languages, other models.

## What did not work

- **INT8 experts, first attempt.** (A later design with stored row scales does save prompt time and is still being tested.) Four layouts gave correct results, but none was measurably faster. Best 2.37 ms against 2.44 ms for exact, within noise. Others took 2.5 to 4.1 ms. Gathering tokens and unpacking weights dominate there. Adding experts to the quality test barely changed KL (0.032 against 0.030 on docs), so quality is not the obstacle. Draft kept in `.cache/m5max/drafts/`.
- **8,192-wide inputs** (80 projections per chunk). Rounding the input takes about as long as the multiply saves.
- **One scale per 256 columns.** Error with a large outlier channel fell from 6.7% to 2.5%, but model KL only improved from 0.030 to 0.024 on docs and speed gains disappeared.
- Waiting for the rounding step on the shared command queue deadlocks, because later buffers are already enqueued. The copy uses its own queue.

## Tools

[int8_probe.mm](../validation/gguf/int8_probe.mm) screens input types without a model. [int8_check.cpp](../validation/gguf/int8_check.cpp) compares projections with the exact build. Unit tests: [test_int8_prompt.py](../tests/test_int8_prompt.py). Other GPUs are untested. Chips without the tensor unit fall back to exact kernels by a capability check, which has not been run on such a chip.
