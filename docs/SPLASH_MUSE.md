# How Splash gets its speed with Muse Glimmer

29 December 2026 · Muse Glimmer 1.5 30B, Meta's INT4 Q4_K file · sources at the end

For this study we read Splash's public documentation, release notes and change descriptions, and used our own runs of the released program from 27 December. We opened no source file of Splash for it, and none of its code is in MetalPort. Our own INT8 tests were added the same night. This is true for this study of 29 December. MetalPort's own engine of 1 January was also informed by a written description of Splash 1.9.3's public source, see [How it was designed](NATIVE_ENGINE.md#how-it-was-designed).

**Splash has no single trick. On the M5 it multiplies in INT8, gives part of each layer to the Neural Engine, and checks drafts at close to memory speed. On the M4 the Neural Engine is the main one.** INT8 inputs need care: with one scale per token, as in Meta's training, our results got measurably worse. With finer scales they did not.

## Where the time goes on the M5

MacBook M5, 10 GPU cores, prompt of 2,048 tokens. Measured on 27 December, one or two runs each. Products per second are calculated from the size of the layers.

| | Time to first token | Tokens/s | Products/s |
|---|---:|---:|---:|
| Splash 1.9.2, GPU and Neural Engine | 3.5 s | 585 | 13.9 T |
| Splash 1.9.2, GPU alone | 5.1 s | 398 | 9.5 T |
| MetalPort, exact mode, prompt calculation only | 9.8 to 10.3 s | 198 to 208 | 4.7 to 4.9 T |
| llama.cpp | 16.4 s | 125 | 3.0 T |

Of the 6.6 s between us and Splash, about 4.9 s are GPU work and 1.6 s the Neural Engine.

## The techniques

The last column describes MetalPort on 29 December. Since then fast mode built with `--pieces` has rows 1 to 5, see [where we are now](#where-we-are-faster-than-splash-and-where-not).

| # | What Splash does | Evidence | MetalPort today |
|---|---|---|---|
| 1 | **INT8 inputs.** The M5's matrix unit multiplies INT8 at twice the rate of 16-bit numbers. Splash uses it for prompts and, with this file, for writing too | It states 30 to 32% less GPU time for prompts on an M5 Max. Not measured by us on Muse | Exact mode multiplies 16-bit numbers. Fast mode has INT8 inputs, 1.1 times as fast as our best exact kernel. A trial build reaches 1.4 times, see below |
| 2 | **Neural Engine for prompts.** It computes part of each feed-forward layer while the GPU does the rest, and works on one half of the prompt piece while the GPU does the attention of the other | Measured: 1.47 times the prompt speed on our M5. Off for mixture-of-experts models such as Qwen4 in the version we tested | A test program only. Not in the engine |
| 3 | **Drafts checked near memory speed.** Weights are unpacked in registers and read once for up to 16 rows | Its log: 123 ms for a cycle with 2 rows, 124 with 16. Reading the weights and the draft once takes about 113 ms on this Mac (calculated) | About 180 to 195 ms per cycle with 8 rows (draft 27 to 42, check 154). A check of 9 to 16 rows takes 249 to 263 ms, in a trial build 187 to 200 |
| 4 | **Smaller weights in memory.** In this file the eight groups of a block share one scale, so the repeated scales are left out | It states 1.3 GB less memory. We found the same regularity in every block | Used in some kernels, but the file is still read whole |
| 5 | **Draft of 16 rows, checked as a tree** with several candidates per position | It states that single candidates kept 16 to 25% fewer tokens per cycle. In our runs both engines needed about as many cycles on the texts that matched | A single chain |
| 6 | **Settings per chip**, measured at the first start | Documentation | Fixed limits per chip |

The memory figure in row 3 assumes 153.6 GB/s. It means that **drafting on the M5 has little room beyond Splash**: about 10% per cycle. Beyond that only more accepted tokens per cycle help.

## INT8 inputs: tested the same night

Meta publishes how the INT4 file was trained: weights in 4 bits with one scale per 256, and inputs in INT8 with **one scale per token** for every linear layer. On 27 December we had built that input rounding (the flat kernels) and dropped it for its error of 2 to 10%. This study first called that a mistake, because the training contained the same rounding. **The test says otherwise: one scale per token costs 1.1 to 1.6% perplexity here.** Finer scales do not.

M5 with 10 GPU cores, prompt of 2,048 tokens, three runs each. Perplexity is the change against llama.cpp b13044 with its standard error, on four pieces of 4,096 tokens. The limit was set before: change plus two standard errors below 1% on both texts.

| Build | Input scales | Tokens/s | Perplexity, documents | Perplexity, code | Within the limit |
|---|---|---:|---:|---:|---|
| Exact mode (`museLong`) | none, 16-bit | 195 to 199 | same scores | same scores | yes |
| `museToken` | one per token, exact weights | 225 | +1.44% ± 0.26 | +1.13% ± 0.22 | **no** |
| `museFlat` | one per token | 338 to 342 | +1.60% ± 0.26 | +1.09% ± 0.22 | **no** |
| `museFlat3328` | one per 3,328 columns | 307 | +0.69% ± 0.16 | +0.24% ± 0.13 | no, by 0.01 |
| `museFlat512` | one per 512 | 195 to 196 | +0.07% ± 0.10 | +0.13% ± 0.09 | yes, but no faster |
| `museFlat256` | one per 256 | not timed | +0.16% ± 0.09 | +0.13% ± 0.08 | yes |
| `museWideWalk` | one per 256, exact weights | 228 | +0.03% ± 0.08 | +0.02% ± 0.07 | yes |
| **`museMix`** | one per token for gate and up, one per 256 for the rest | **276 to 277** | +0.34% ± 0.11 | +0.25% ± 0.10 | **yes** |

- **Rounding the weights again is harmless:** `museToken` and `museFlat` differ only in that, and score the same.
- **A few very large inputs do the damage.** They set the scale for the whole token. For gate, up, attention and output they sit mostly in the same columns, for the down product they move.
- **Lookup check:** `museMix` found 50 of 60 codes in prompts of about 5,000 tokens, llama.cpp also 50, with the same ten missing. These questions are easy, so they exclude heavy damage only.
- **Next:** calculate the columns with the large inputs separately and give the rest one scale. Written on 30 December, see below.

### Large columns apart (`museApart`)

Tested on 30 December 2026 on the M5. **`museApartOnce` is the fastest trial that stays within the quality limit: 311 tokens/s at 2K**, where the aim was 300. `museApartAll`, with the same scores, read 299 to 301. `museMix` read 266 on the same morning, `museLong` in exact mode 186. The Mac was 4 to 6% slower than on 29 December.

| Build | 2K tokens/s | Documents | Code | Codes found, llama.cpp 50 of 60 |
|---|---:|---:|---:|---:|
| `museMix`, 29 December | 266 (277 then) | +0.34% ± 0.11 | +0.25% ± 0.10 | 50 |
| `museApart` | 288 | +0.13% ± 0.09 | +0.26% ± 0.08 | 50 |
| `museApartFew` | 292 to 293 | +0.24% ± 0.10 | +0.20% ± 0.08 | 50 |
| `museApartAll` | 299 to 301 | +0.14% ± 0.10 | +0.34% ± 0.09 | not run |
| **`museApartOnce`** | **311** | +0.14% ± 0.10 | not run, same scores as `museApartAll` | 50 |

Perplexity over 4 parts of 4,096 tokens, ± one standard error. Speeds are the median of three runs, for `museApartOnce` of six. At 8K `museApartOnce` reads 293 tokens/s, `museApartAll` 280 to 283 and `museMix` 263.

For every 128 tokens the GPU picks the columns whose values are largest compared with the size of their token: up to 64, or 256 for the long rows of the down product (128 in `museApartFew` and `museApartAll`). The matrix unit multiplies them with 16-bit inputs, the rest as in `museFlat`. An earlier version kept a list of single large values, and normal GPU code multiplied it. That cost more than it saved.

Error of single products against exact arithmetic, with weights of this file and recorded inputs (13 to 14 layers, two texts of 64 tokens each, 192 weight rows of each tensor):

| Product | `museWideWalk`, passed | One scale per token, failed | `museApart` |
|---|---:|---:|---:|
| gate | 0.7% | 2.1% | 0.8% |
| up | 1.4% | 3.9% | 1.4% |
| down | 2.1% | 11% | 2.9% |
| query, key, value | 0.9 to 1.8% | 2.8 to 5.7% | 0.9 to 1.8% |
| attention output | 2.1% | 5.3% | 2.1% |

`museMix`, which also passed, has the higher error for gate and up. The recordings hold 64 tokens per text and a real group 128, so the down product may be somewhat worse in a real prompt.

**Where the time goes.** We had calculated 320 to 330 tokens/s. A gate product of 2,048 tokens takes 24.9 ms with one scale per token and 29.4 ms in `museApart`: 1.5 ms go into finding the columns and splitting the inputs (0.9 ms without the columns), about 1.8 ms into collecting the weights of the columns again for each group of 128 tokens, 1.2 ms into the small product. `museApartAll` takes the same columns for all tokens and collects their weights once: 28.0 ms. That works because large values stay in the same columns in all products except down. With one set for both recorded texts the errors rise from 0.78 to 0.79% (gate), 1.48 to 1.51% (up) and 2.6 to 2.8% (attention output), but from 3.9 to 4.7% for down with 128 columns, so down keeps a set for each group.

**Preparing shared inputs once (`museApartOnce`).** Gate and up read the same inputs, and so do query, key, value and the attention gate, but in `museApartAll` each product prepares them again. `museApartOnce` keeps the prepared inputs in a buffer of its own (14 MB for 2,048 tokens) until a product with other inputs comes, or until a node writes to the tensor they came from. We had calculated about 6 ms less for each layer, 4.7% more speed. Two tests with three runs each gave 305 against 300 tokens/s and, in the opposite order, 315 against 301. The first alone misses the 3% that we had set as the limit, both together give 3.6%. At 8K the gain is 4.5%. The kernels are unchanged, and the score digests equal those of `museApartAll` after prompts of 1, 33, 500, 2,048 and 4,101 tokens. Of the 411 products, 201 find their inputs ready. [`t_muse_host.cpp`](../validation/gguf/t_muse_host.cpp) runs the host code of both builds on a made-up layer without a GPU: the calculations are the same, no two calls touch the same memory without a barrier, and the inputs are prepared 4 times instead of 9.

The builds are in [`build_t_muse_trained`](../validation/gguf/build_t_muse_trained.py) and [`build_t_muse_apart`](../validation/gguf/build_t_muse_apart.py). They are trials and not part of a release. Rounding belongs to fast mode only: exact mode promises llama.cpp's scores.

Splash's contributors report −0.5% ± 0.2% and +0.6% ± 0.4% perplexity for INT8 inputs with this file, and its documentation +0.06% ± 0.47% over 24 prompts (calculated from its log-likelihood). Splash uses a scale for every 64 inputs. We have not tested its quality. It also rounds while it writes, but states that a single request writes as fast without. So we need no INT8 inputs for writing.

**Neural Engine beside the GPU**, one large product with made-up weights: with 16-bit inputs it adds 3.7 to 4.0 T products/s (1.43 to 1.50 times the GPU alone), with INT8 inputs 6.5 to 7.1 T (1.83 to 1.92 times). A whole prompt gains less.

INT8 inputs looked too inexact for it at first (2 to 10% error). With the few large columns apart they are not: the Neural Engine can take rows of the same product that `museApart` calculates. On real weights and inputs of 14 layers it adds an error of at most 0.02%, against 0.8 to 2.0% from the rounding itself ([`t_muse_share`](../validation/gguf/t_muse_share.py)). It needs weights in parts of about 3,300 columns: the long rows of "down" run at 1.7 T products/s whole and at 8.2 T in six parts.

A whole feed-forward layer on both chips ([`t_muse_layer`](../validation/gguf/t_muse_layer.py), real weights and inputs of layers 5 and 50, 2,048 tokens) has the same error as on the GPU alone. It takes 75 to 76 ms with the best split, not 91: 1.20 to 1.23 times as fast, where the aim was 1.35. For a whole prompt that gives about 355 tokens/s, calculated. The chips wait for each other:

| Best split of layer 5, 74.6 ms | GPU | Neural Engine |
|---|---:|---:|
| gate and up | 33 ms | 31 ms |
| adding the parts, activation, inputs of down | 16 ms | idle |
| down | 19 ms | 15 ms |
| first inputs, last sums and handovers | about 7 ms | idle |

So the Neural Engine rests for about 40% of the layer, and during all of the attention. It has to work on another half of the prompt in that time, as Splash's does. Calculated, that could reach about 500 tokens/s.

## M4 is a different case

The M4's GPU has no matrix unit, and Splash states that INT8 runs there at 0.9 times the 16-bit rate. So technique 1 falls away, and 2 becomes the main one.

| M4, 10 GPU cores, Muse Glimmer | |
|---|---:|
| Most a GPU of this size can read, calculated at 1.58 to 1.8 GHz | 85 to 97 tokens/s |
| Splash 1.9.0 on a MacBook Air, one user's report | 133 to 148 tokens/s |
| Feed-forward layer there, GPU alone and with the Neural Engine | 243 and 67 ms |

Splash is faster there than the GPU could be on its own. **No GPU kernel can close that gap. MetalPort needs the Neural Engine to match Splash's prompt speed on an M4.**

For an M4 Max with 32 GPU cores we expect roughly 230 tokens/s from a good GPU-only engine and about 470 from Splash. Both are calculated from published numbers of the 40-core version, whose Neural Engine is the same size.

**Measured on 30 December 2026 on an M4 Max** (32 GPU cores, 36 GB, macOS 26.5.1): one feed-forward layer of 2,048 tokens on both chips is 1.95 times as fast as on the GPU alone, 77 ms instead of 151 ([`t_muse_layer_m4`](../validation/gguf/t_muse_layer_m4.py), layers 5 and 50, aim 1.35). The GPU calculates its rows with the half products of exact mode, the Neural Engine takes 63% of the rows in INT8. The error of the layer is 1.7% and 3.6%, below the 2.2% and 4.5% of `museApartOnce`, which passed the quality tests. Beside a busy GPU the Neural Engine does 9 T products/s there in parts of 3,328 columns, and the GPU (5.8 T with Apple's product) does not slow down. This is a test program, not part of the engine.

**The whole model there, the same day** ([`build_t_muse_share`](../validation/gguf/build_t_muse_share.py), a trial build on top of fast mode, not part of any mode yet):

| Prompt of made-up tokens, median of 3 | 2,048 | 8,192 |
|---|---:|---:|
| Fast mode | 204 tokens/s | 199 |
| Fast mode with the M2 kernels | 230 | 223 |
| The same with the Neural Engine | **373** | **355** |

That is 1.83 and 1.79 times fast mode, or 1.62 and 1.60 times the fastest GPU-only build. The aim was 1.35. Perplexity rises by 0.14% ± 0.06 on documents and 0.09% ± 0.06 on code (limit 1%), and 99.1% and 99.5% of the most likely tokens stay the same. The harder question test, run on this Mac: 484 of 840 answers right, 483 in exact mode, with 95% confidence at most 0.4 points worse (limit 3). Its texts have about 3,200 tokens, of which the Neural Engine helps with the first 2,048. The Neural Engine shares 153 products of each 2,048-token piece, and everything else gives the same scores as fast mode. Pieces below 1,229 tokens stay on the GPU, so short questions gain nothing.

Splash 1.9.2 on this Mac, median of three rounds: 517 tokens/s at 3,929 tokens, and **231 with its Neural Engine turned off**, where MetalPort's fast mode has 226 with the M2 kernels. So on an M4 Max nearly all of Splash's lead in reading is the Neural Engine. Its log states a split of 74% of the rows in two steps from 1,024 tokens, and estimates 74.8 ms for the feed-forward layer of 2,048 tokens. Ours takes 77 ms. So the rest of its lead, 517 against 373, should come from overlapping that layer with the attention. For writing the Neural Engine makes no difference: 69.5 and 70.4 tokens/s.

**In pieces, the same evening** ([`build_t_muse_halves`](../validation/gguf/build_t_muse_halves.py)). A prompt is calculated in pieces of 1,024 tokens, so the GPU does the attention of one piece while the Neural Engine does feed-forward rows of another. The Neural Engine now takes 79% of these rows:

| Prompt of made-up tokens, median of 3 | 700 | 1,115 | 2,048 | 3,929 |
|---|---:|---:|---:|---:|
| Trial with the Neural Engine, one piece | | | 373 tokens/s | |
| In pieces | 241 | 335 | **471** | **455** |

With 11,457 tokens it reads 415 tokens/s. Attention costs more in a longer context, and it stays on the GPU.

What we learned on the way:

- **Both chips at full load do not slow each other down.** The GPU reads 219 tokens/s beside a busy Neural Engine and 221 alone.
- **The order alone changes no score bit.** With fused operations off, or with llama.cpp's reordering off, the pieces give the scores of fast mode exactly. With both on, other operations get fused, and fast mode rounds those anyway.
- **Adding the Neural Engine's results took about 16 ms per layer**, because a few weights were looked up again for every 64 tokens. They are now fetched once for a product, with the same scores.
- **Pieces of 512 tokens are worse**, 410 tokens/s: the Neural Engine does 7.4 T products/s with them instead of 8.7. More than 15,872 rows also slowed it down. Both turned out to be a matter of [block size](#the-neural-engine-in-blocks-of-256-rows-faster-than-splash-on-both-macs).
- Reading 4,096 tokens at once keeps four pieces under way and gives 480 tokens/s instead of 457, but needs more memory. It was not used in that version, [now it is](#the-processor-as-a-third-worker).

Perplexity rises by 0.17% ± 0.08 on documents and 0.17% ± 0.06 on code (limit 1%). 98.9% and 99.4% of the most likely tokens stay the same. The engine needs 0.7 GB more memory for it. `build_modes --pieces` builds it into fast mode, and the engine turns it on only on an M4 Max with macOS 26. Before that the GPU reads the whole prompt. In that version, prompts with fewer than 615 tokens and short ends of longer prompts stayed on the GPU.

The harder question test, run there with this build: 490 of 840 answers right, 483 in exact mode, with 95% confidence at most 0.03 points worse (limit 3). A trace of one of its texts of about 3,200 tokens showed 459 products on the Neural Engine, so all full pieces used it. In a first run it was off: attention gets a list of cache rows when many sequences share one cache, and the pieces refused that. That run was stopped and does not count. MetalPort's own engine does not use such lists.

An open proposal for Splash also moves the attention projections to the Neural Engine. Its author reports 1.5 to 1.6 times the prompt speed on an M4 Pro with another dense model. So Splash has not reached the limit there either.

### The processor as a third worker

With prompts in pieces, the GPU and the Neural Engine were both busy nearly all the time. So a third unit had to help. From the M4 on, each cluster of processor cores has a matrix unit of its own (SME). [`build_t_cores`](../validation/gguf/build_t_cores.py) uses it for the same INT8 products as the Neural Engine, with exact 32-bit sums. On the M4 Max it does 3.5 T products/s. **All three work at full speed at the same time:** 3.5 T beside 5.8 on the GPU and 7.3 on the Neural Engine.

| Rows of a feed-forward product, pieces of 1,024 tokens | Neural Engine | Processor | GPU |
|---|---:|---:|---:|
| Gate and up, 19,968 rows | 13,312 | 5,120 | 1,536 |
| Down, 6,656 rows | 4,352 | 1,792 | 512 |

The split of 30 December. [It has changed since](#the-neural-engine-in-blocks-of-256-rows-faster-than-splash-on-both-macs). Before, the Neural Engine had 15,872 and 5,312 rows and the GPU the rest. What brought the time down for 3,921 tokens, prompt only:

| Step | Reading |
|---|---:|
| Before | 458 tokens/s |
| Processor takes the GPU's rows | 470 |
| New split among the three | 512 |
| 4,096 tokens at once instead of 2,048, and the last product of a piece handed over before the attention of the next | **562** |

- **The split decides.** In the second line the GPU was idle for a third of the time and the Neural Engine set the pace.
- **4,096 tokens at once** keep four pieces under way. With two pieces the other units waited about 3 ms per piece for the GPU. Memory for a step is reserved only for the rows that stay on the GPU, which saves 2.8 GB. `batch=2048` read at 507 tokens/s. (It also saved another 3 to 4 GB. Most of that was [a mistake that is fixed now](#working-memory-for-long-prompts).)
- **Prompts of 641 to 1,280 tokens** are read in two small pieces, with a second pair of Core ML models for 640 tokens. The small models use fewer rows, because the Neural Engine is less efficient there (7.4 T instead of 8.7), and share the unpacked weights with the large ones. 1,218 tokens read at 463 tokens/s instead of about 340.
- **Prompts of 65 to 429 tokens** stay on the GPU, but the processor takes its 5,120 and 1,792 rows. 199 tokens take 0.96 s instead of 1.11, 256 take 1.08 s instead of 1.26. The Neural Engine does not help there: a model for 640 tokens takes the same time for 256.
- A first version of this wrote past the end of short products and gave invalid scores. The engine stopped with an error, and a test now checks the bound.
- A chip without this unit, M1 to M3, gives those rows to the GPU. On the M5 it is left out.

Perplexity against llama.cpp, four texts of 4,096 tokens: +0.13% ± 0.08 on documents and +0.02% ± 0.07 on code with 4,096 rows at a time, +0.11% ± 0.08 and +0.09% ± 0.06 with 1,216. With 200 rows at a time and two texts: +0.04% ± 0.07 and −0.06% ± 0.05. The limit is 1%. In the [harder question test](../validation/gguf/t_muse_questions.py), 488 of 840 answers were right, 483 in exact mode: +0.6 points, with 95% confidence not more than 0.3 points worse (limit 3). The part with the older split had +0.26% ± 0.12 and +0.16% ± 0.09.

**The cost:** the processor's performance cores are busy while a prompt is read, so other programs get less of them in these seconds, and the Mac draws more power. We have not measured the power.

### Writing on the M4 Max

Splash and MetalPort keep about the same number of tokens per drafting step: 3.9 to 4.7 against 3.8 to 5.0 for short prompts, 3.8 against 3.6 after 3,929 tokens. The difference is the time of a step. Splash's log gives 59 ms for a check of 8 rows, and its steps take about 61 ms in all. Ours, with 11 ms of drafting included:

| ms per step | Short prompt | After 3,929 tokens |
|---|---:|---:|
| Before | 87 to 102 | |
| [Weights as 4-bit codes](../validation/gguf/build_t_m4_checks.py) in the check | 69 | 74.5 |
| The same, two weights unpacked at a time, and [attention for a few rows](../validation/gguf/build_t_attn_few.py) | 66 | 69 |
| [Weights without repeated scales](#weights-without-repeated-scales) | **64** | **66** |

- **Attention over a long text** kept too few threads busy: 7.7 ms of a step. Each head's stored text is now divided among 16 groups, which takes about 4.
- **The large feed-forward products** are limited by calculation as much as by memory. A 6656 x 19968 product of 8 rows takes 0.24 ms now, 0.36 in llama.cpp, and 0.21 if the GPU only reads the weights. Mixing 16-bit and 32-bit numbers brings at most 2%.
- So better kernels of this kind can save perhaps 3 ms more.

Perplexity with 8 rows at a time, 4,096 tokens, against llama.cpp: −0.001% ± 0.004 on documents and +0.008% ± 0.005 on code. The most likely token was the same every time.

**Checked and not built: the processor as a second worker for checks.** While MetalPort writes, the M4 Max GPU is fully busy and reads about 254 GB/s, less than the memory can deliver. Four cores that read another 40 GB/s slow it by 1% only. But a hand-over from the GPU to the processor and back takes about 100 µs with Metal's shared events, and a whole layer of a check about 1 ms. The up and gate products together would save about 0.03 ms per layer, the down product nothing. That is 1.5 of 62 ms at best. Reading is different: there a product takes 10 ms.

### Weights without repeated scales

A Q4_K block has room for eight scales and eight minimums. In the Muse file and in its draft model all eight are the same. [`build_t_compact`](../validation/gguf/build_t_compact.py) keeps one pair for each block, 132 bytes instead of 144, and puts all codes of a row side by side. It converts the weights while they are loaded and checks every block. The scale stays exact, the minimum is rounded to 16 bits.

| M4 Max, fast mode | Before | Now |
|---|---:|---:|
| Drafting step, short prompts | 67.0 to 67.5 ms | 64.3 to 64.7 ms |
| Drafting step after 3,929 tokens | 69.2 ms | 66.2 ms |
| Writing without drafting | 23.2 tokens/s | 25.1 tokens/s |
| Memory of the engine after a long request | 20.4 GB | 19.0 GB |

- We expected 3 to 4 ms and got 2.7 to 3. In the first build it was 0.5 to 1, because the engine works on 16 rows of weights at a time here. That is right for the usual layout, but the new one needs 32.
- **Perplexity against llama.cpp**, 8 rows at a time: −0.007% ± 0.009 on documents, +0.008% ± 0.008 on code. Long prompts, with the Neural Engine: +0.26% ± 0.12 and +0.16% ± 0.09, before +0.21% ± 0.11 and +0.12% ± 0.09 (limit 1%). Of six test answers of 192 tokens, four stayed the same. Two went another way after 80 and 35 tokens.
- **Code that does not know the layout** gets a copy of the matrix in the usual one, so it stays right and costs memory only. In all tests with Muse no copy was needed. [`t_compact_check`](../validation/gguf/t_compact_check.cpp) tries every row count, a view and a matrix with several scales.
- It works only with files like this one. Others stay as they are. It is part of fast mode with `MP_M2_UNIT=1`, which the engine sets on an M4 Max for builds with `--pieces`. `MP_M2_NO=COMPACT` turns it off. The kernels use nothing that needs macOS 26. They were run on the M4 Max only.

### Inputs in 16 bits for checks on the M4 Max

A check of 16 rows needed two readings of the weights here, and its kernel shuffled the inputs and added them up again for every 16 rows of weights. [`build_t_m4_half`](../validation/gguf/build_t_m4_half.py) prepares the inputs once for each product: 16-bit numbers with a factor for every token, and their sums over 256 columns.

| M4 Max with 32 GPU cores, one product alone, ms | 16 rows | 8 rows |
|---|---:|---:|
| 6656 x 19968 | 0.449 → 0.374 | 0.232 → 0.207 |
| 19968 x 6656 | 0.489 → 0.378 | 0.240 → 0.210 |
| 6656 x 4096 | 0.112 → 0.084 | 0.057 → 0.056 |

- **Writing:** steps with mostly 8 rows take 61 instead of 64 ms. Checks of 16 rows pay off more often, and the engine finds that out by itself when it starts.
- **Perplexity against llama.cpp**, 4 pieces of 4,096 tokens (limit 1%): documents +0.020% ± 0.018 with 8 rows at a time and +0.020% ± 0.018 with 16, code −0.002% ± 0.003 and −0.004% ± 0.003. The most likely token was the same in at least 99.94% of places.
- Taking the norms and SwiGLU into the same pass, as on the M5, made steps 0.6 to 0.8 ms longer here. It stays off, `MP_HALF_ROWS=2` turns it on, and `MP_HALF_ROWS=0` turns all of it off.
- Only fast mode has it, only for weights in the compact order, and only on Macs without a matrix unit where the M2 parts are on. The shaders compile for macOS 13 to 15, but they were run on macOS 26 only.

**Tried on the M5 and left out: a small copy of the output matrix for the draft.** With 2 of the 4 bits of each weight ([`build_t_draft_copy`](../validation/gguf/build_t_draft_copy.py), 357 MB) the product alone took 3.8 instead of 5.0 ms. In the engine a draft took 21.5 instead of 21.4 ms, so nothing was gained.

### A tree of guesses

A draft is often unsure between two words. A chain has to pick one, and if that is wrong, all later guesses are lost. A check of 8 rows costs the same whatever they hold, so [`build_t_tree`](../validation/gguf/build_t_tree.py) lets some rows hold the second choice. The rows of a branch see the text and their own ancestors only.

| M4 Max, 12 texts of 256 tokens, fast mode | Chain | Tree |
|---|---:|---:|
| Tokens per step, after a long prompt | 3.42 | 3.70 |
| Writing after a long prompt, tokens/s | 51.5 | 55.9 |
| Writing code / JSON / a story | 63 / 68 / 63 | 68 / 75 / 69 |

- **The answers are the same.** All 12 had the same 256 tokens as with the chain. The model decides about every token as before, only the guesses differ. Rows sit in another order in the cache, so other answers can round differently, as fast mode does anyway.
- **Which guesses:** the most likely ones first, counting the whole branch. A sure passage gives a chain, an unsure one more branches. Recorded drafts predicted 4.26 instead of 3.95 tokens per step for seven guesses.
- **More than eight rows** need a second pass over the weights here, 98 instead of 53 ms, and pay off rarely.
- **Flattening the draft's probabilities first is in the build, but off.** Muse's draft is too sure of itself: guesses it gave 83% were right in 68%. With flatter ones the tree puts some guesses less deep. In the merge check on the M5 it showed no gain: 0.05% more tokens kept for each step in the mean of four texts, and twelve texts 1.6% slower in one visit each, which is too few to call it a loss. `MP_DRAFT_TREE=2` turns it on.

  | M5, 31 December 2026, two rounds in turns | Tokens per step | Tokens/s |
  |---|---:|---:|
  | Code | 5.10 → 5.31 | 37.8 → 38.8 |
  | JSON | 6.38 → 6.54 | 47.2 → 47.6 |
  | Story | 4.90 → 5.00 | 36.1 → 36.3 |
  | Question about a long text | 4.64 → 4.81 | 31.7 → 33.0 |

  All answers stayed the same. On an M4 Max it lost: 24 texts of 128 tokens, one round, were 0.9% slower on average, from −10.5% to +6.3%. In sure passages the lower numbers made checks shorter. So it is used only where a check of 16 rows costs about as much as one of 2. `MP_DRAFT_TREE=1` and `2` force the draft's own probabilities or the flatter ones.
- `MP_DRAFT_TREE=0` gives the chain. Only fast mode built with `--pieces` has the tree, and only without `audit`. Other chips are not tested.

### Reading again: less waiting between products

A timeline of each step, 31 December 2026, showed 7 of the GPU's 33 ms per piece and layer in products of few rows, at half the speed of the large ones, and 6 ms in putting the other workers' rows together. [`build_t_m2_together`](../validation/gguf/build_t_m2_together.py) changes three things:

- **Products of the same input run side by side.** Up and gate read the same input, and so do four products of the attention. Each wrote it out again and waited for the last thread of the one before. That took 1.5 ms per layer. It changes no score bit.
- **SwiGLU in one step.** The sums of the Neural Engine and the processor became 32-bit results of up and gate, then a SwiGLU result, and then the rounded input of the next product. Now one kernel writes the SwiGLU result in 16 bits: +4%.
- **No rows of the down product for the GPU.** 512 rows of 19,968 columns took 2.6 ms, the same work in the other two products 1.2 ms. The Neural Engine takes 4,864 rows of it now instead of 4,352, and 12,288 instead of 13,312 of the other two.

Together 562 became 596 tokens/s at 3,900 tokens. The first change alone brought nothing: the GPU got faster, and then the Neural Engine and the processor were what everyone waited for. Only the new split used the gain. Now the GPU and the Neural Engine are both busy for about 94% of the time.

Perplexity against llama.cpp (limit 1%): +0.09% ± 0.12 on documents and +0.00% ± 0.10 on code with long prompts, +0.10% ± 0.14 with pieces of 700 tokens, −0.01% ± 0.01 with 16.

### What each part brings, and where we are faster than Splash

Measured on the night of 30 December 2026 on the M4 Max. One part at a time is turned off in the same build, the median of two rounds. A whole request is a prompt of 3,929 tokens and 256 new ones.

| Fast mode without | Reading, tokens/s | Whole request | Writing code / JSON / a story |
|---|---:|---:|---:|
| nothing, all parts on | **575** | **11.3 s** | 67 / 72 / 64 |
| the Neural Engine | 217 | 22.8 s | |
| work on two pieces at once | 204 | 24.0 s | |
| the processor cores | 386 | 14.7 s | |
| our kernels for checks | 573 | 13.8 s | 43 / 46 / 41 |
| the tree of guesses | 575 | 11.6 s | 62 / 69 / 58 |
| weights without repeated scales | 573 | 11.6 s | 64 / 69 / 62 |
| our attention for a few rows | 574 | 11.5 s | 66 / 72 / 63 |
| all of these | 201 | 27.1 s | 41 / 45 / 39 |

Splash with its three-round median: reading 512, whole request 11.9 s, writing 70 / 72 / 67. MetalPort in the same test: 570, 11.1 s and 67 / 70 / 68. [The next step](#reading-again-less-waiting-between-products) is not in this table.

- **Reading is where we are faster, and the processor cores make the difference.** Splash uses the GPU and the Neural Engine. Without the cores we read 386 tokens/s and would be behind it. With them it is 575.
- **The Neural Engine alone is not enough.** It has to work on one piece while the GPU does the attention of another. If the two take turns, reading is no faster than without the Neural Engine.
- **Writing is level, not faster.** Both engines read the weights once per step, and both keep about the same number of tokens. Our own kernels for checks bring the most, half as much speed again.
- Parts overlap, so the losses do not add up.

### The Neural Engine in blocks of 256 rows: faster than Splash on both Macs

Until 31 December 2026 the Neural Engine got its rows of a product in one piece. We then measured one product in many shapes on both chips. **Cut into blocks of 256 rows and 3,328 columns, the same product takes two thirds of the time**, with identical sums:

| One product for 1,024 tokens on the M4 Max | In one piece | Blocks of 256 rows |
|---|---:|---:|
| Up or gate, 12,288 rows | 9.6 ms | 6.1 to 6.4 ms |
| Down, 4,864 rows | 11.8 ms | 8.0 ms |
| Products per second | 8.7 T | about 13.5 T |

- **Why:** more than about 512 rows of weights at a time are slow. Our explanation is that they no longer fit into the engine's own memory and are then fetched again and again. The traffic fits it: on the M5 an up product moved 538 MB before and 95 to 120 MB in blocks.
- The speed stays the same for any number of rows, so the engine can take nearly all of them. With pieces of 640 tokens it does 12 T products/s instead of 7.4.
- The M5 behaves the same way. Four Core ML models now serve both chips.

| Rows for pieces of 1,024 tokens | Neural Engine | Processor | GPU |
|---|---:|---:|---:|
| M4 Max, gate and up / down | 15,360 / 5,120 | 3,840 / 1,536 | the rest: 768 / 0 |
| M5, gate and up / down | 15,360 / 5,120 | 0 / 0 | the rest: 4,608 / 1,536 |

The M5's fewer processor cores were the slowest of the three with any useful share, 556 to 562 tokens/s against 573, so they are left out there. More rows for the Neural Engine brought nothing on either Mac, and many more made them slower.

**What it brings, prompt only:** 597 to 700 tokens/s on the M4 Max and 470 to 573 on the M5, for 3,900 tokens.

Perplexity against llama.cpp (limit 1%, ± one standard error):

| Rows at a time | Documents | Code |
|---|---:|---:|
| M4 Max, 4,096 | 0.00% ± 0.13 | +0.07% ± 0.11 |
| M4 Max, 700 | +0.01% ± 0.15 | |
| M5, 2,048 | +0.35% ± 0.15 | +0.10% ± 0.12 |
| M5, 640 | +0.30% ± 0.14 | |
| M5, 190 | +0.31% ± 0.14 | |

The M5 loses more than the M4 Max, probably because its GPU part multiplies in INT8 too. The harder question test, run on the M4 Max with this build: 484 of 840 answers right, 483 in exact mode, with 95% confidence at most 0.7 points worse (limit 3). It was not run on the M5.

**Short questions on the M5.** The matrix unit works on 256 tokens at a time, and empty places cost as much as full ones. [`build_t_unit_share`](../validation/gguf/build_t_unit_share.py) now gives the last tokens a tile of 64, 128 or 192. The first token of a 190-token question comes after 0.63 s instead of 0.76, with 290 tokens after 0.99 s instead of 1.16. In the comparison below it was 0.60 s, and Splash needed 0.46. Starting the Neural Engine from 200 tokens made the M5 slower.

**Short questions on the M4 Max.** The Neural Engine had no share of prompts below 430 tokens: its models were made for 640 and 1,024 tokens and take the same time however few they get. [`build_t_first`](../validation/gguf/build_t_first.py) adds models for up to 128, 256, 384 and 512 tokens with fewer rows, because loading the weights is most of the work there. Measured on 31 December 2026, the same build with these models off and on in turns, two rounds:

| M4 Max, tokens | Off | On | Perplexity against llama.cpp, documents | Code |
|---|---:|---:|---:|---:|
| 60 | 345 ms | 345 ms | | |
| 100 | 595 ms | 561 ms | +0.13% ± 0.10 | +0.02% ± 0.08 |
| 190 | 864 ms | 718 ms | +0.06% ± 0.11 | −0.00% ± 0.09 |
| 300 | 1,368 ms | 1,003 ms | +0.25% ± 0.12 | |
| 400 | 1,766 ms | 1,234 ms | +0.22% ± 0.11 | −0.02% ± 0.09 |
| 700 | 2,028 ms | 2,040 ms | | |

At 250 tokens the change was +0.15% ± 0.10 for documents and +0.16% ± 0.08 for code. Perplexity is from two trial builds before the last one, with the same models, rows and kernels: two parts of 4,096 tokens, ± one standard error. In the documents runs every shared product ran on the Neural Engine. A chat question of 190 tokens has its first token after 693 ms instead of 868 (six requests each). Reading 3,969 tokens (5.5 s) and writing stay as they were. The models need 0.40 GB more memory once all are loaded. macOS compiles a model at its first use on a Mac, which made one prompt wait 3 seconds, so they are loaded in the background and a prompt whose model is not ready is read as before.

On the M5 they make a short question slower: 190 tokens took 674 ms instead of 583 (medians of six runs). Longer prompts gain, so the engine uses them there from 350 tokens on (`MP_FIRST_LEAST`) and does not load the two smaller ones. Medians of three rounds on the M5, old and new in turns:

| Prompt tokens | before | with models from 350 tokens |
|---|---|---|
| 190 | 580 ms | 580 ms |
| 450 | 1,461 ms | 1,113 ms |
| 1,115 | 2,165 ms | 2,184 ms |
| 3,929 | 6,743 ms | 6,780 ms |

The M5 has models of its own in the folder `share/m5` of a build (0.7 MB), with more rows for the Neural Engine than on the M4 Max (384 tokens: 11,264 and 3,584 rows, 512 tokens: 11,520 and 3,840). `build_t_first.both` makes both sets. Accuracy on the M5 at 450 tokens, against stock on the documents text (2 pieces of 4,096 tokens): perplexity +0.23 ± 0.14%, before +0.11 ± 0.14%, all products on the Neural Engine. The model for 350 to 384 tokens is not checked there on its own. `MP_FIRST=0` turns all of them off.

Tried and dropped: products with the same input handed over together, and the attention's gate on the Neural Engine. Both together gave 725 ms for the question, against 686 for the plain version in another run.

**The first visible text.** A Muse answer begins with markup that nobody sees, and checking it took a step of its own. In fast mode the engine now remembers the markup of the last two answers to the same kind of prompt. What both have in common goes behind the next prompt as a guess and is checked in the same pass. The model still chooses every token, and wrong guesses are removed. So nothing is written down for Muse, and the first answer after a start gets no guess. The first token also leaves before the draft model reads the prompt. With a 190-token question the first text came after 869 ms instead of about 945 on the M4 Max with the short models off, and after 579 instead of 717 on the M5 (three rounds in turns). On the M4 Max both together bring it from 946 to 693 ms (five rounds in turns), where Splash 1.9.3 took 850 in a separate test. `MP_GREET=0` turns the guesses off.

### Where we are faster than Splash, and where not

Three rounds side by side on each Mac, 31 December 2026, median. Splash 1.9.2, the same model file:

| | M4 Max: Splash | M4 Max: MetalPort | M5: Splash | M5: MetalPort |
|---|---:|---:|---:|---:|
| Reading 1,115 tokens, tokens/s | 445 | **543** | 489 | **525** |
| Reading 3,929 tokens | 515 | **722** | 554 | **600** |
| First token, short question | 0.85 s | 0.87 s | **0.46 s** | 0.60 s |
| First token, 3,929 tokens | 7.6 s | **5.4 s** | 7.1 s | **6.5 s** |
| Writing code / JSON / a story | 69 / 70 / 61 | 69 / 70 / 66 | **38 / 48 / 39** | 38 / 43 / 35 |
| 3,929 tokens and a 256-token summary | 12.0 s | **10.2 s** | 14.9 s | 15.1 s |

Before [the working memory shrank](#working-memory-for-long-prompts), macOS moved up to 1.3 GB to disk in some of our rounds on the M5. In these rounds nothing was moved, for either engine. Our whole requests there took 14.8, 15.4 and 15.1 s, Splash's 14.1, 14.9 and 15.3: about level.

**Reading: faster on both Macs.** What makes the difference:

1. **Small blocks for the Neural Engine** bring 17% on the M4 Max and 22% on the M5. Without them the M5 would still be behind.
2. **Nobody waits.** The Neural Engine works on one piece of the prompt while the GPU does the attention of another. On the M4 Max the processor's matrix unit is a third worker.
3. **One INT8 scale per token** with the few large columns apart. That is our own scheme and lets the GPU, the Neural Engine and the processor share the rows of the very same product.

We have not timed Splash's single layers, so this explains our speed and not its.

**Writing: level on the M4 Max, still behind on the M5.** A step on the M5 takes 133 to 135 ms, Splash's cycle 123 to 124 by its log. Of ours, 90 ms go to the three feed-forward products and 10 to the output matrix, which is read twice: for the check and for the draft. The products read about 129 GB/s inside a step, and the same kernel alone in a test 135 to 141. (An earlier version of this page said 147 to 154. The test program counted 144 bytes for a block of weights that has 132.) **So the kernel is close to what this memory gives, and about 5 ms per step may be left.** **Load slows it further.** The same text took 133 ms per step when the Mac was rested, 141 to 147 during and after long requests, and 134 after 30 seconds of rest or in a new engine. So the chip gets slower when it is warm. Splash's cycles grew from 124 to 128 ms in the same comparison. Swapping was our first suspect, but with none left writing is hardly faster.

**Checked and not built: a shorter word list for the draft.** The output matrix has about 200,000 rows, and the draft could read the first ones only. With 131,072 rows 1 to 2% of the tokens of English, code and JSON could no longer be guessed, 12% in a small sample of Thai, French, Japanese and German. It would save about 2 of 133 ms.

**Checked and not built: a small matrix for the target's own choice.** The target could look for its best word in a smaller copy of the output matrix and calculate exact scores for a few hundred words only. That needs a proof that no other word is better, because the answer may not change. The bound we tried keeps the copy in 2,048 learnt directions and limits the rest by the lengths of its two parts. In recorded texts 48 to 64% of the length of the last hidden state lies outside these directions. Even with 1,023 exact scores the proof worked in 1.5% of the rows. So the target always uses the whole matrix.

**Checked and not built: checks of more than 16 rows on the M5.** The matrix unit takes 16 rows of tokens at a time, so 24 rows read the weights twice. A trial kernel unpacked them once for two times 16 rows. Its sums were right (compared with FP64), but it was slower everywhere:

| M5, 31 December 2026, one product alone, two rounds | 8 to 16 rows | 24 rows |
|---|---:|---:|
| 6,656 × 19,968, today's kernel | 0.49 to 0.50 ms | |
| The same, unpacked once | 0.57 to 0.58 ms | 0.67 ms |
| 19,968 × 6,656, today's kernel | 0.51 to 0.52 ms | |
| The same, unpacked once | 0.58 ms | 0.65 ms |

On recorded drafts of 24 texts, 23 guesses instead of 15 kept 5% more tokens (4.82 instead of 4.59 per step). A third more time for these products costs far more than that. Today's kernel takes the same time for 8 and for 16 rows, so it waits for the memory, and every check on the M5 is full: 15 guesses, as many as the draft was trained to make.

**Checked and not built: attention on the Neural Engine.** On the M5 the GPU is the slowest part of reading, and the Neural Engine is idle for about 30% of the time. It can take two products of the attention whole, the gate and the output (each 6,656 × 4,096), in 2.2 to 2.4 ms at 12 T products/s. The answers to the test prompts stayed the same, but reading 3,929 tokens became slower:

| M5, 31 December 2026 | Tokens/s |
|---|---:|
| Today's build | 548 to 580 |
| The output on the Neural Engine | 535 and 543 |
| The gate | 488 and 493 |
| Both | 484 to 512 |
| Both, and fewer feed-forward rows for it | 530 to 539 |

The Neural Engine takes its work in order. A short product of the attention waits there behind two long feed-forward products of another piece, 16 ms, and the GPU waits for it. Another order of the work solves this, but needs three pieces of the prompt at a time. The M5 has two, because more pieces need more memory. With three, a prompt of about 3,000 tokens was read at 560 tokens/s instead of 492 with the old order, against 545 for today's build with two. That is 3% for more memory, on a Mac where macOS already swapped (1.6 GB more during that test). On the M4 Max there is nothing to gain: the GPU, the Neural Engine and the processor are each busy for more than 90% of the time.

### Working memory for long prompts

Reading in pieces reserved far more memory than it used. In each of the 52 layers every piece took its own view of the attention mask and of the list of cache rows. These are inputs, and llama.cpp's scheduler copies every view of an input to the GPU. Four pieces made 208 copies of a mask, 8.4 MB each. Now each piece has one view for all layers.

| Working memory with a context of 16,384 | Before | Now |
|---|---:|---:|
| M4 Max, batches of 4,096 tokens | 7.9 GB | 2.0 GB |

It was reserved for as long as the engine ran, also while it wrote. On an M5 with 32 GB and other programs open, two of three rounds of a comparison moved 1.2 and 1.3 GB to disk before the change, and none of three after it. The answers to the test prompts stay the same, token for token. Perplexity on the M5 against llama.cpp, two parts of 4,096 tokens of documents: −0.04% ± 0.15. Reading is as fast as before or up to 4% faster, writing about the same.

## What to do, in this order

1. **Shorter drafting steps on the M5.** 133 ms against about 124. The products already run near the speed of the memory, so the way there is to read less: the output matrix is read twice in each step.
2. **Short questions on the M5**, 0.60 s against 0.46. The Neural Engine does not help there, and the GPU's products already run at the speed of the bare test.
3. **On the M4 Max:** prompts of 641 to about 1,000 tokens still use pieces of 640 tokens. The smaller models could serve them too.
4. **Attention on the Neural Engine** with four pieces at a time. Since the working memory shrank, this no longer makes an M5 with 32 GB swap, and it read 3,929 tokens at 598 tokens/s in a trial, against 567 to 584 without. It needs two more Neural Engine models and another order of the work.
5. **Make `--pieces` part of a normal build**, after tests on more Macs. Today it is a build option and does nothing on other chips.

Done since the first version of this list: large columns apart, the Neural Engine for the feed-forward layers, overlapping pieces and cheaper cycles.

## Not known

- Which of Splash's layers are faster than ours. We have no timing of its single layers.
- How much INT8 brings on the 10-core M5. The 30 to 32% are Splash's figure for the M5 Max.
- Splash 1.9.3 came out on 28 December. It states 5 to 8% less time to the first token with this file on M5 Pro and Max. We tested 1.9.2.

## Sources

- Splash 1.9.2: [internals](https://github.com/incoai/splash/blob/1.9.2/docs/internals.md), [models](https://github.com/incoai/splash/blob/1.9.2/docs/models.md), [activation precision](https://github.com/incoai/splash/blob/1.9.2/docs/server.md#activation-precision), [performance](https://github.com/incoai/splash/blob/1.9.2/docs/performance.md), [1.9.3](https://github.com/incoai/splash/releases/tag/1.9.3)
- Change descriptions and reports: [INT8 prompts for Muse](https://github.com/incoai/splash/pull/1375), [Neural Engine for attention projections, open](https://github.com/incoai/splash/pull/691), [Neural Engine idle time on an M4 Max](https://github.com/incoai/splash/issues/328), [its share on an M4 Max](https://github.com/incoai/splash/issues/332)
- Meta: [training recipe](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/main/qat_quantization_spec.json), [model page](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)
- M4: [MacBook Air report](https://github.com/dimostzim/glimmer-splash-opencode#readme)
- Our runs: `glim-*`, `muse-rate`, `muse-spikes` of 27 December, `muse-kl-*`, `muse-speed-*`, `muse-rows-*`, `muse-ane-rate-*`, `lookup` of 29 December, private. Kernels: [`build_t_muse_flat`](../validation/gguf/build_t_muse_flat.py), [`build_t_muse`](../validation/gguf/build_t_muse.py)

MetalPort is independent of the projects named here. [Licences and notes](../THIRD_PARTY.md#ideas-and-comparisons).
