# How Splash gets its speed with Muse Glimmer

29 December 2026 · Muse Glimmer 1.5 30B, Meta's INT4 Q4_K file · sources at the end

For this study we read Splash's public documentation, release notes and change descriptions, and used our own runs of the released program from 27 December. We opened no source file of Splash for it, and none of its code is in MetalPort. No GPU was used today.

**Splash has no single trick. On the M5 it multiplies in INT8, gives part of each layer to the Neural Engine, and checks drafts at close to memory speed. On the M4 the Neural Engine is the main one.** Meta trained this file for INT8 inputs, so that rounding costs little here.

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

| # | What Splash does | Evidence | MetalPort today |
|---|---|---|---|
| 1 | **INT8 inputs.** The M5's matrix unit multiplies INT8 at twice the rate of 16-bit numbers. Splash uses it for prompts and, with this file, for writing too | It states 30 to 32% less GPU time for prompts on an M5 Max. Not measured by us on Muse | Exact mode multiplies 16-bit numbers. Fast mode has INT8 inputs, 1.1 times as fast as our best exact kernel. A faster version was dropped, see below |
| 2 | **Neural Engine for prompts.** It computes part of each feed-forward layer while the GPU does the rest, and works on one half of the prompt piece while the GPU does the attention of the other | Measured: 1.47 times the prompt speed on our M5. Off for mixture-of-experts models such as Qwen4 in the version we tested | A test program only. Not in the engine |
| 3 | **Drafts checked near memory speed.** Weights are unpacked in registers and read once for up to 16 rows | Its log: 123 ms for a cycle with 2 rows, 124 with 16. Reading the weights and the draft once takes about 113 ms on this Mac (calculated) | About 185 ms per cycle, most with 8 rows |
| 4 | **Smaller weights in memory.** In this file the eight groups of a block share one scale, so the repeated scales are left out | It states 1.3 GB less memory. We found the same regularity in every block | Used in some kernels, but the file is still read whole |
| 5 | **Draft of 16 rows, checked as a tree** with several candidates per position | It states that single candidates kept 16 to 25% fewer tokens per cycle. In our runs both engines needed about as many cycles on the texts that matched | A single chain |
| 6 | **Settings per chip**, measured at the first start | Documentation | Fixed limits per chip |

The memory figure in row 3 assumes 153.6 GB/s. It means that **drafting on the M5 has little room beyond Splash**: about 10% per cycle. Beyond that only more accepted tokens per cycle help.

## A mistake we made

Meta publishes how the INT4 file was trained: weights in 4 bits with one scale per 256, and **inputs in INT8 with one scale per token** for every linear layer. It also allows 16-bit inputs.

On 27 December we built exactly that input rounding (the flat kernels) and dropped it, because its results were 2 to 10% away from the 16-bit ones. For most models that is the right test. For this file it is not: the training already contained that rounding. The rounding rule in our kernel is the same as Meta's, except that Meta stores the scale in 16 bits. Our kernel also rounds the weights to one scale per row, which was not part of the training (0.5 to 0.9% error).

| Kernel, 2,048 tokens on the M5 | Gate or up product | Down product | All feed-forward layers, calculated |
|---|---:|---:|---:|
| Stock | 56.6 ms | 60.8 ms | 9.0 s |
| Exact mode, `musePairWalk` | 45.8 ms | 49.7 ms | 7.3 s |
| Fast mode, `museWideWalk` | 41.4 ms | 45.1 ms | 6.7 s |
| **Dropped, the flat kernels** | **24.9 ms** | **27.1 ms** | **4.0 s** |

The same applies to the Neural Engine, where we ruled out INT8 inputs for the same reason. In our test with made-up weights it did 6.5 T products/s beside a GPU doing 5.1 T, 1.81 times the GPU alone.

**What this could bring on the M5, calculated and not built:** the flat kernels in all large layers give about 300 to 340 tokens/s, and the Neural Engine on top about 400. That closes about three quarters of the gap in time and still leaves Splash ahead. It must first pass a quality test on whole answers. It can only be fast mode: exact mode promises llama.cpp's scores.

Splash's contributors report −0.5% ± 0.2% and +0.6% ± 0.4% perplexity for INT8 inputs with this file. Splash uses a scale for every 64 inputs, finer than Meta's, so its numbers do not prove ours.

## M4 is a different case

The M4's GPU has no matrix unit, and Splash states that INT8 runs there at 0.9 times the 16-bit rate. So technique 1 falls away, and 2 becomes the main one.

| M4, 10 GPU cores, Muse Glimmer | |
|---|---:|
| Most a GPU of this size can read, calculated at 1.58 to 1.8 GHz | 85 to 97 tokens/s |
| Splash 1.9.0 on a MacBook Air, one user's report | 133 to 148 tokens/s |
| Feed-forward layer there, GPU alone and with the Neural Engine | 243 and 67 ms |

Splash is faster there than the GPU could be on its own. **No GPU kernel can close that gap. MetalPort needs the Neural Engine to match Splash's prompt speed on an M4.**

For an M4 Max with 32 GPU cores we expect roughly 230 tokens/s from a good GPU-only engine and about 470 from Splash. Both are calculated from published numbers of the 40-core version, whose Neural Engine is the same size.

An open proposal for Splash also moves the attention projections to the Neural Engine. Its author reports 1.5 to 1.6 times the prompt speed on an M4 Pro with another dense model. So Splash has not reached the limit there either.

Writing on the M4 depends on memory speed and on cheap checks of 8 rows. The M2 kernels in MetalPort are made for GPUs without a matrix unit and are the natural start.

## What to do, in this order

1. **Quality test** on the M5: score distance, perplexity and lookup questions, against 16-bit inputs. [Two builds](../validation/gguf/build_t_muse_trained.py) tell the two roundings apart: `museToken` rounds only the inputs, as in the training, and `museFlat` also the weights. It decides points 2 and 3.
2. If it passes: use it in fast mode for prompts, and time whole prompts.
3. **Neural Engine for the feed-forward layers**, through Apple's public Core ML. Splash uses a private interface, which Apple can change without notice. Open: some whole layers gave wrong results on the M2, and the cause is not known.
4. Cheaper cycles: 8 rows cost us 38 ms more than one row, and the draft 25 to 41 ms where reading it takes about 11 (calculated).
5. On the M4 Max, run `splash` and `splash-gpu` in [compare_engines](../validation/gguf/README.md#compare-engines-on-one-mac). The difference shows what the Neural Engine is worth there.

## Not known

- Which of Splash's layers are faster than ours. We have no timing of its single layers.
- How much INT8 brings on the 10-core M5. The 30 to 32% are Splash's figure for the M5 Max.
- Splash 1.9.3 came out on 28 December. It states 5 to 8% less time to the first token with this file on M5 Pro and Max. We tested 1.9.2.

## Sources

- Splash 1.9.2: [internals](https://github.com/incoai/splash/blob/1.9.2/docs/internals.md), [models](https://github.com/incoai/splash/blob/1.9.2/docs/models.md), [activation precision](https://github.com/incoai/splash/blob/1.9.2/docs/server.md#activation-precision), [performance](https://github.com/incoai/splash/blob/1.9.2/docs/performance.md), [1.9.3](https://github.com/incoai/splash/releases/tag/1.9.3)
- Change descriptions and reports: [INT8 prompts for Muse](https://github.com/incoai/splash/pull/1375), [Neural Engine for attention projections, open](https://github.com/incoai/splash/pull/691), [Neural Engine idle time on an M4 Max](https://github.com/incoai/splash/issues/328), [its share on an M4 Max](https://github.com/incoai/splash/issues/332)
- Meta: [training recipe](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/main/qat_quantization_spec.json), [model page](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)
- M4: [MacBook Air report](https://github.com/dimostzim/glimmer-splash-opencode#readme)
- Our runs: `glim-*`, `muse-rate`, `muse-spikes`, `muse-ane-rate-*` of 27 December, private. Kernels: [`build_t_muse_flat`](../validation/gguf/build_t_muse_flat.py), [`build_t_muse`](../validation/gguf/build_t_muse.py)

MetalPort is independent of the projects named here. [Licences and notes](../THIRD_PARTY.md#ideas-and-comparisons).
