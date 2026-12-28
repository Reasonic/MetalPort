# M5 Max: final builds, Splash comparison and what to do next

27 December 2026 · Qwen4-35B-A3B UD-IQ4_XS · 40 GPU cores, 128 GB · single requests

Everything here was measured on the rented M5 Max on 27 December unless a line says "calculated" or "estimate". Run numbers such as `163859` name logs in `.cache/m5max/team/runs/`. The team's full log is `.cache/m5max/team/BOARD.md`. Both are private and stay local. No default changed.

## Result

Same prompts, same model file, one job, two rounds in rotated order, no score hashing (run 163859). Each request generates 1,024 tokens.

| Engine | Prompt 16K / 32K, tokens/s | Generation 16K / 32K, tokens/s | Total 16K / 32K |
|---|---:|---:|---:|
| MetalPort public `0e98f4b` | 3,294 / 3,225 | 155 / 125 | 11.58 / 18.36 s |
| MetalPort exact, `exactAllRelease` | 4,221 / 4,142 | 201 / 162 | 9.00 / 14.26 s |
| MetalPort optional, `fastTileChain` (not exact) | 5,899 / 5,809 | 231 / 172 | 7.21 / 11.60 s |
| Splash 1.9.2, default options, DFlash2 draft | 9,121 / 8,961 | 352 / 225 | 4.72 / 8.22 s |

- The exact build takes 22.3% less time than the public version at both lengths. The optional build takes 37.7% and 36.8% less.
- Splash finishes 1.53 and 1.41 times as fast as the optional build, and 1.91 and 1.73 times as fast as the exact build.
- Generated texts differ between the exact build, the optional build and Splash, so part of the generation difference depends on how many drafted tokens each text happens to accept.

## The two builds

Both can be installed in one backend and chosen with `--mode exact` (default) or `--mode fast`, see [Exact and fast mode](NATIVE_ENGINE.md#exact-and-fast-mode).

| | Exact | Optional |
|---|---|---|
| Name | `t_exact_prompt:exactAllRelease` | `t_decode_release:fastTileChain` |
| File in `validation/gguf/` | `build_t_exact_prompt.py`, sha256 `cb91a29b1ebc…` | `build_t_decode_release.py`, sha256 `c80389aa…` |
| Folder on the rental | `build-exactAllRelease-cb91a29b-own` | `build-fastTileChain-c80389aa` |
| Results | Same token IDs, text and score hashes as `exactStack` | Different scores and sometimes different text |
| Use | Any supported model | **Qwen4 only**, until another model passes a perplexity test |

### What the exact build passed

- 16 prompt lengths from 1 to 9,500 tokens on Qwen4 and Qwen3.5-0.8B, 64 of 64 (145504).
- Answers of 6,000 tokens at depth 3 and 4,000 tokens at one draft per cycle (145219).
- Four long requests that crashed an earlier build, plus a 26,314-token prompt (145919, token IDs only).
- Uses not tested before: mixed lengths in one engine, saved prompts, no draft plugin, a 131,072-token context, depth 4 to 7: 58 of 58 with score hashes (152916, 154402).
- Qwen2.5-1.5B, SmolLM2-360M and Muse-Glimmer-30B: all equal to `exactStack` (150940, 162117).
- An order check that watches every GPU read, write and wait: no fault (143254). All 22 faults planted on purpose were found.

### Quality of the optional build

- KL against the exact build 0.0208 on 12 unused text slices. Perplexity +0.056% ± 0.143% (125544, 130212).
- Two parts of it cost 0.6% perplexity on the small Qwen3.5-0.8B. That is why it is limited to Qwen4.
- 144 questions with known answers (last run 164720): 94 of 120 single-answer questions right against 90 for the exact build, and 222 of 240 lookup items against 223. No loss seen. A real loss under about 3 points would not show. The replies come from `t_decode_fixed:fastTileChain`, which has the same kernels. The frozen build changes only the draft ring and the guard for other models.
- With this build the text can depend on whether drafting is on. In the exact builds it cannot.

### Fault found and repaired

The first "final" builds of the day could crash on long answers. Draft inputs go through a 64 MB ring. When the ring was filled exactly to its end, the next write went behind it. A second fault stopped the worker after about 1,245 cycles with one draft per cycle. Both are repaired in the two builds above. **Do not use any build with `2d244d28` or `c3e6fc8b` in its folder name.**

## Why Splash is faster

For these measurements Splash ran as a black box: we ran the release, read its log, and read its public documentation. Separately, an [earlier review](SPLASH_DENSE.md) read parts of the public Apache-2.0 source of Splash 1.9.1. No Splash code was imported into MetalPort.

| | Splash | MetalPort optional | Run |
|---|---:|---:|---|
| 12 everyday prompts, mean generation, tokens/s | 277 | 174 | 151248 |
| Tokens per cycle there | 3.68 | 2.61 | |
| Time per cycle there | 13.3 ms | 15.0 ms | |
| Prompt of 1 / 32 / 512 tokens | 9.5 / 19 / 73 ms | 53 / 146 / 204 ms | 143928, 150215 |
| Prompt of 2K / 8K / 32K tokens | 221 / 891 / 3,630 ms | 395 / 1,342 / 5,523 ms | |

1. **Rounding is not the main reason.** With INT8 prompt inputs switched off, Splash still reads about 7,500 tokens/s. Requests take only 5 to 10% longer (141328).
2. **More tokens per cycle.** This explains 1.41 of its 1.60 times generation lead (calculated). It drafts 8 rows at once and checks a tree of up to 16, with several candidates per position.
3. **Cheap extra rows make that possible.** On real text each extra row costs Splash 0.52 ms (160414). Ours costs 1.2 ms from 4 to 8 rows and 2 ms from 8 to 16 (144202).
4. **Its fixed cost per cycle is lower too.** At 4 rows its whole cycle takes 11.0 ms and ours 15.0 ms. Expert weights are only about 4 ms of ours.
5. **Short prompts.** We lose 40 to 50 ms on every request that drafts, and about 43 ms more from 17 tokens on.

All measurements of Splash: [SPLASH_M5_MAX.md](SPLASH_M5_MAX.md).

Quality looks equal: Splash got 98 of 144 questions fully right and our exact reference 97. A loss below about 7 points would not show.

### How strong the evidence is

**Ruled out by measurement** (runs 170046 and 171149, macOS hardware counters around each request):

- **The Neural Engine.** It used 0 mJ in every Splash request. Its status page says the split is off for this model because its layers are not all dense. `--disable-ane` gave the same prompt time.
- **Clock speed and idle time.** All engines ran at the top GPU state for 95 to 100% of the time. The GPU was off for at most 3%.
- **INT8 rounding as the main cause.** See point 1 above.

**Shown for generation.** Tokens per cycle and time per cycle multiply to the whole lead: 1.41 × 1.13 = 1.60. Choosing 8 or 16 rows by cost brings Splash nothing measurable against always 8 (164248), so 8 rows is our target.

**Where our generation step loses time** (runs 172326 and 171820, GPU ms, 16K context). The sums are measured without tracing. The split between parts is an estimate that takes the same tracing cost off every operation. At 4 rows our whole cycle takes about 15.0 ms and Splash's 11.0 ms, at 8 rows 19.4 ms with a DFlash2 draft against 13.0 ms.

| Work in one check | Optional build, 4 rows | Reachable (calculated) | Wider test build, 8 rows | Reachable (calculated) |
|---|---:|---:|---:|---:|
| About 1,000 small 32-bit operations | 2.2 | 1.2 | 2.5 | 1.3 |
| Experts | 3.2 | 2.7 | 5.6 | 4.3 |
| Dense layers and head | 6.1 | 5.7 | 6.5 | 5.7 |
| Attention and recurrent layers | 1.1 | 1.1 | 1.3 | 1.3 |
| **Sum** | **12.6** | **10.6** | **15.9** | **12.6** |

These explain about half of the difference per cycle: 2.0 of 4 ms, and 3.2 of 6.4 ms. The rest is unexplained. Fewer operations, 16-bit streams, a cheaper draft or CPU work beside the GPU are guesses.

**Only partly shown for prompts.** We have no timings of Splash's single layers, so which of them are faster is not known. Two measurements point at our own engine:

- For the same prompt both use about the same GPU energy, 186 J (optional build) and 192 to 195 J (Splash) at 16K. Splash spends it in 1.80 s at about 107 W, we in 2.78 s at 66 W. Our GPU is busy but does less at a time.
- Per 4,096 prompt tokens the optional build needs 657 ms (run 170822). Splash's rate comes to about 449 ms. The gap is about 208 ms.

| Part of our prompt piece | Now | Reachable (calculated) | Basis |
|---|---:|---:|---|
| 32-bit streams: residual update, convolution, copies, products, expert sum | 127 ms | 60 ms | 16-bit versions take 0.35 to 0.55 of the time in isolation (171527) |
| Dense layers | 232 ms | 145 ms | All at 50 T products/s. Our Q5_K layers reach 50.6, the others 7 to 47. Limit of the chip 64 |
| Experts | 134 ms | 80 ms | Now 30 T products/s, same goal of 50 |

Together about 208 ms, as large as the gap. **This is arithmetic, not proof.** The three savings have not been built, and routed experts may not reach the rate of dense layers. Times come from a traced run that is about 12% slower than a normal one. Building the 16-bit streams first is the cheapest real test. It changes scores, so it belongs in the optional build and needs the perplexity test.

One exact saving showed up on the way: 15 ms per piece go into joining the convolution's 3 old rows with the 4,096 new ones. A convolution that reads both places needs no copy (up to 2%, not built).

## What the chip can do

From about 3,000 model-free tests (agent `atlas`, runs 143612 to 162748). Use these to predict a kernel before writing it.

- **The matrix unit works on 16 rows.** Eight rows take as long as 16. A dense layer costs 3 to 7% more at 16 rows than at one if every weight is unpacked once for all rows, into registers, with half-precision inputs rounded to nearest. Best tile: 16 rows × 32 outputs × 32 inputs, 8 SIMD groups per threadgroup.
- **Dense layer time** = packed bytes ÷ R + 4 to 6 µs. R in GB/s: IQ4_XS 417, Q5_K 458, Q6_K 486, Q8_0 545. Error −12 to +10%.
- **Expert layer time** = 10.7 µs + 3.83 µs per *distinct* expert, for one to four rows each. Reading once per row instead costs 3.8 µs for every row.
- **Memory** 600 GB/s for large reads, also for random 4 to 64 KB blocks. About 3,000 GB/s while the data stays under 8 MB.
- **Peak products per second** 64 T for INT8, 32 T for half precision, 7.7 T for exact FP32.
- **Barrier** 1 µs. **Empty dispatch** 0.13 µs. **Copy between compute passes** 15 µs, so copy with a compute kernel.
- **Threadgroups:** 160 or more fill the chip. Exactly 40 reach half of it.
- **Small layers side by side** cost far less than one after the other.
- **No slowdown** over 30 seconds of full load.

Repeat the map on another Mac with `python validation/gguf/t_atlas_map.py run OUT.json quick` (109 s on the M5 Max) and compare with `t_atlas_map.py compare A B`. The M5 Max reference is `.cache/m5max/results/t_atlas_reference_quick_161513.json`.

## Next steps, by expected gain

| # | Work | Evidence so far | Kind |
|---|---|---|---|
| 1 | Short prompts: one graph plan per engine (`quick`), few-row kernels (`few`, exact) or smaller tiles above 16 rows (`shortWide`, optional) | First token earlier: 21 ms, 20 to 22 ms, 33 to 36 ms at 21 to 33 tokens (155737, 163349, 171604). **Whole requests did not get faster**: `shortWide` +0.6% on 12 prompts, because other text needs other numbers of cycles (171951). `quick` with `few` slowed generation slightly (170230) | Exact and optional versions |
| 2 | Checks of 4 to 16 rows: unpack each weight once, read each distinct expert once | Isolated layers: 16 rows for 3 to 7% more. Expert part of 16 rows 9.5 ms (calculated) against about 16 ms traced | Optional |
| 3 | Then draft more per cycle: a tree, or DFlash2 where it is sure | DFlash2 with today's 8-row check of 16.2 ms loses 7 to 11% on 14 prompts and wins on mathematics, code and JSON | Optional |
| 4 | Drafting depth by text: 2 on prose, 5 to 7 on mathematics | 0 to +6% on prose, +6 to +22% on mathematics, calculated only | Exact |
| 5 | `nextAll`: faster score sums in attention and recurrent layers | −2.2 to −2.3% prompt time, hashes equal. Not run through full requests or the order check | Exact |
| 6 | Prompt speed of the optional build: 16-bit streams, then dense layers and experts nearer to the chip's limit | About 67, 87 and 54 of 657 ms per 4,096 tokens (calculated) | Optional |
| 6a | First part of 6, built after the rental: [`t_fast_streams:rows16`](../validation/gguf/build_t_fast_streams.py) keeps the residual streams as 16-bit integers with one scale per row | **Not run on a GPU with a model yet.** Kernels compile. About 28 of 657 ms per 4,096 tokens, calculated from the kernel test 171527 and the trace 170822. Made-up streams: rounding after 80 layers stays at or below 56% of the block input's own | Optional |
| 7 | Muse-Glimmer: `exactStack` and the control differ from official llama.cpp in scores, depending on context size | Older fault, text equal (140429, 162117) | Repair |

Two directions came from the last hour's test of [uzu, Inferrax and Splash](COMPETITORS_M5_MAX.md): a plain-integer 4-bit weight format, and a check whether IQ4_XS weights cost recall in long texts.

Closed ideas are in the team board and [DISCOVERY.md](DISCOVERY.md). Do not repeat: a warm-up command for the GPU, INT8 rows in sparse attention, wider matrix tiles for experts, stopping rules for drafting without cheaper widths.

## Limits

One machine, one main model, greedy decoding, one request at a time. Two rounds per length in the final table. No sampling or concurrency test. No result here says anything about the base M5 or the M2.
