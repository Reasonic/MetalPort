# Where Qwen4 spends time on an M5

**Build a shared Metal path for quantized projections first.** Dense matrix operations account for about 30% of sampled prompt work and 62% of sampled single-token work. Start with Q5_K and Q8_0 projections, then apply the same approach to routed expert matrices. For generation, the most useful experiment is to measure how quickly the main model can verify a short block of tokens while sharing those weight reads.

**Keep direct generation as the default.** Qwen4's native multi-token prediction (MTP) raised generation from 35.63 to 51.70 tokens/s on the 16K orders task. It also added 5.41 seconds before the first token. A 192-token answer finished 3.70 seconds later. More importantly, the 1,024-token answer changed.

These results are from one 10-core M5 with 32 GB, Qwen4-35B-A3B UD-IQ4_XS and the existing packed b13044 backend. The RTX 4070 supplied compatibility references. All inference measurements below are local to the M5.

## Measured time to a complete answer

The [request records](../evidence/qwen4/bottlenecks/requests.json) include individual timings, weight and build hashes, output checks and counters. The tables show medians of three timed requests following a full warmup. Input and output lengths are exact. All 192-token trials and warmups matched both the direct token IDs and text.

| Fresh input, 192 output tokens | Prompt tokens/s | First token | Generation tokens/s | Total | Observed total range |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16,384 orders tokens, direct | 895.60 | 18.30 s | 35.63 | **23.70 s** | 23.49–23.86 s |
| Same, MTP depth 1 | 688.10 | 23.82 s | 45.31 | 28.06 s | 27.89–28.07 s |
| Same, MTP depth 2 | 691.41 | 23.70 s | 49.45 | 27.55 s | 27.55–27.62 s |
| Same, MTP depth 3 | 691.08 | 23.71 s | 51.70 | 27.40 s | 27.38–27.75 s |
| Same, MTP depth 5 | 692.98 | 23.65 s | 50.01 | 27.44 s | 27.42–27.55 s |
| Same, depth 3 with experimental replay | 802.32 | 20.42 s | 51.78 | 24.07 s | 24.03–24.19 s |
| 32,768 code tokens, direct | 867.72 | 37.78 s | 34.78 | **43.27 s** | 43.24–43.29 s |
| Same, MTP depth 3 | 667.45 | 49.11 s | 44.01 | 53.45 s | 53.25–53.52 s |
| Same, depth 3 with experimental replay | 774.81 | 42.30 s | 44.01 | 46.62 s | 46.60–46.95 s |

The [existing replay experiment](QWEN4_REPLAY.md) keeps the four-row recurrent update available when speculative rollback is enabled. With identical depth and accepted proposals, this recovered **3.29 seconds at 16K and 6.80 seconds at 32K** before the first token. Decode speed barely changed. This makes prompt preparation a separate optimization problem. The remaining setup cost includes other work that these measurements do not isolate.

The first token consumed 77% of direct 16K wall time and 87% at 32K. Even instantaneous generation would leave 18.30 s and 37.78 s respectively. The joint targets of 1,600 prompt and 90 generated tokens/s imply approximately **12.36 s and 22.60 s** for these requests, before extra overhead.

## Where the GPU spends time

The [command-buffer measurements](../evidence/qwen4/bottlenecks/trace.json) are grouped by the actual query width. Each cell gives a share of sampled GPU time and the average milliseconds per sampled graph. Dense includes the vocabulary projection. Experts combine the gate/up/SwiGLU interval with the down projection. Attention includes the indexer and top-k masks. Recurrent includes gated delta, convolution and adjacent operations. Each interval is counted once.

| Group | Orders prompt, 2,048 tokens | Code prompt, 2,048 tokens | Orders decode, 1 token |
| --- | ---: | ---: | ---: |
| Dense projections | 30.4% · 704.6 ms | 29.6% · 708.9 ms | 61.5% · 18.39 ms |
| Routed experts | 22.0% · 509.9 ms | 22.1% · 527.9 ms | 17.1% · 5.11 ms |
| Attention and indexer | 20.8% · 481.8 ms | 22.0% · 526.1 ms | 5.4% · 1.60 ms |
| Recurrent updates | 10.4% · 241.9 ms | 10.2% · 244.2 ms | 3.2% · 0.95 ms |
| Remaining intervals | 16.4% · 379.3 ms | 16.1% · 385.1 ms | 12.8% · 3.84 ms |

The largest Q5_K shape, 2,048 inputs by 12,288 outputs, took about 254 ms per sampled orders prompt graph and 4.09 ms per decode graph. The Q8_0 projection from 4,096 to 2,048 took 3.31 ms per decode graph. The 248,320-row Q6_K output projection took another 3.18 ms. A faster attention kernel alone has comparatively little leverage on single-token latency.

These are direct-generation samples from the instrumented warmup. The 16K trace contained two prompt graphs and **two single-token graphs**. The 32K trace contained four prompt graphs. We checked attention dimensions, complete graph coverage, output hashes and the [trace collector](../validation/gguf/trace_report.py). Splitting command buffers can change scheduling. The instrumented runs had one timed repeat each, at 23.76 s and 43.98 s. A sampled interval can include fused neighbors. These measurements cannot distinguish memory bandwidth from arithmetic saturation or establish steady-state decode shares at other context lengths.

## How much could each engine save?

These are planning scenarios, not measured improvements. Assume one entire group runs 1.25× as fast, with no extra setup or overlap. Its cost falls 20%. Multiply that fraction by the sampled share and the corresponding phase duration. The estimates use first-token and remaining wall time as phase proxies. The code and longer-answer columns reuse the two 16K single-token samples for decode. This is the least certain part of the projection.

| Priority | Component | 16K orders, 192 out | 32K code, 192 out | 16K orders, 1,024 out | 32K code, 1,024 out |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Dense projections | 1.78 s | 2.91 s | 4.68 s | 5.87 s |
| 2 | Routed experts | 0.99 s | 1.86 s | 1.80 s | 2.68 s |
| 3 | Attention and indexer | 0.82 s | 1.72 s | 1.07 s | 1.98 s |
| 4 | Recurrent updates during direct inference | 0.42 s | 0.81 s | 0.57 s | 0.96 s |

For 1,600 prompt tokens/s, prompt time must fall **44.0% at 16K and 45.8% at 32K**. No individual group covers that gap. Under the same simplified model, accelerating dense and expert operations alone requires 6.25× and 8.71× respectively. Including attention lowers the required common speedup to 2.51× and 2.64×. Including recurrent work as well lowers it to 2.11× and 2.20×. These are required speeds under stated assumptions, with no guarantee that the M5 can achieve them.

Generation at 90 tokens/s requires **11.11 ms per token**, down from about 28.07 ms on orders and 28.75 ms on code. On the orders sample, dense and expert execution alone would need a combined 4.32× speedup if all other costs stayed fixed. A block verifier could amortize weight traffic over several useful tokens. Its effective speed depends on how many guesses survive verification.

## Why a better predictor alone is insufficient

The [counter deltas](../evidence/qwen4/bottlenecks/requests.json) exclude warmup. We divide accumulated server decode time and draft generation time by the number of generated draft blocks. The remainder includes target checks, sampling, state management and synchronization. It is an estimate of their combined cost. Pure verification and rollback were not timed separately.

| 192-token answer | Accepted / proposed per run | Cycles | Draft per cycle | Remaining per cycle | Total budget at 90 tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Orders, depth 1 | 91 / 99 | 99 | 5.71 ms | 36.90 ms | 21.44 ms |
| Orders, depth 2 | 117 / 147 | 74 | 10.46 ms | 41.79 ms | 28.68 ms |
| Orders, depth 3 | 131 / 177 | 59 | 15.21 ms | 47.39 ms | 35.97 ms |
| Orders, depth 5 | 144 / 231 | 47 | 24.94 ms | 56.14 ms | 45.15 ms |
| Code, depth 3 | 122 / 205 | 69 | 15.46 ms | 47.39 ms | 30.76 ms |

At depth 3, the orders run delivered 191 post-first tokens over 59 cycles. With unchanged acceptance, zero draft time would still yield only **68.3 tokens/s**. On code the corresponding bound is **58.4 tokens/s**. Keeping today's proposal cost would leave 20.76 ms for everything else on orders and 15.30 ms on code. That requires roughly 2.28× and 3.10× faster non-draft work. A different acceptance rate changes the budget.

For a fixed generation rate, the break-even output length is one plus the extra first-token seconds divided by the seconds saved per later token. Depth 3 would break even near 621 output tokens on orders and 1,882 on code. Experimental replay moves those estimates to roughly 244 and 752. These are timing projections from 192-token requests. A changed continuation invalidates a quality-preserving speed claim.

## Longer answers and the quality gate

All 192-token checks passed. Extending the same inputs to 1,024 output tokens exposed a repeatable change in both IDs and text. The [stream comparison](../evidence/qwen4/bottlenecks/long-answers.json) records the first differing output token, counting from one. Direct timings below use three timed requests after warmup.

| Fresh prompt | Direct wall time | MTP configurations compared with direct | First different token |
| --- | ---: | --- | ---: |
| 16K orders | 47.35 s (47.04–47.38 s) | Depths 1, 2, 3, 5 and depth 3 with replay | **674** |
| 32K code | 67.32 s (67.19–67.36 s) | Depth 3 with and without replay | **382** |

The follow-up reproduced the original long orders hashes for direct, depth 3 and depth 3 with replay. Every speculative configuration diverged at the same position for its prompt in both the follow-up warmup and first timed request. We stopped those series there and excluded their timings from speed claims. The first 192 IDs still matched in every case. Depth 3 with and without replay gave identical final hashes on each prompt. Other depths gave different final hashes on orders despite first differing at the same position.

These checks establish a failure of exact greedy equivalence. They do not establish which answer is better or whether the cause is rounding, state restoration or another effect. For diagnosis, feed the same correct prefix through each path, compare the top two logits and their margin just before tokens 674 and 382, then compare recurrent state and cache positions before and after forced rejection. This separates a close decision at identical state from a state mismatch.

## Recommended experiment

1. Start with the Q5_K and Q8_0 shapes above. Compare a persistent, bounded layout of the original bits and scales with the packed backend at widths 1, 2, 3, 4, 6, 8 and 2,048. Measure conversion, bytes read, temporary memory, swaps and complete-request latency. The [earlier expansion experiment](QWEN4_REPLAY.md) slowed Q5 execution, so avoid temporary bulk expansion.
2. Reuse that path to score recorded correct continuations in short blocks. Charge full target scoring and state commit. Force rejection at each position and compare subsequent tokens and state with direct decoding. If even free correct proposals miss 90 tokens/s, optimize the verifier before developing another predictor. Treat the result as a synthetic bound.
3. For fresh prompts, extend successful layouts to expert routing, grouping tokens by actual expert load. Measure attention at increasing context lengths alongside that work. Require identical greedy outputs, then repeat on another hybrid model and a dense model. Follow the [release gates](INFERENCE_PLAN.md#5-proposed-release-criteria) before changing defaults.

## Scope and reproducibility

All 40 CUDA jobs and 15 architecture and format replays finished. The replays passed 12,090/12,090 comparisons, with 11,460 numerically equal and a maximum absolute difference of 1.91 × 10⁻⁶. Fixing a CUDA 12.6 linked-binary argument layout regression restored agreement on all 124 linked records. The 76 related tests passed on each Mac build.

The [overnight compatibility record](../evidence/field/overnight-1221.json) covers 184 compiler inputs on both Mac builds, 84 attention cases, 26 edited CuPy probes, 57 exact source replays, live communication and recovery, and 12,090 architecture launches. Six more input sets on 1,000 kernels through four routes and two Mac builds gave 48,000/48,000 paired comparisons within tolerance and 28,794 identical output hashes. Five seed/kernel pairs exceeded the unchanged FP64 threshold on **both** GPUs, involving kernels 281, 361 and 539. The separate original signed panel still has two FP64 exceptions, 281 and 526. The [compatibility plan](../COMPATIBILITY_PLAN.md#what-remains-after-the-rtx-4070-tests) remains at 47/51.

Use the [packed runner setup](QWEN4_METALPORT.md), [orders harness](../metalport/gguf/orders.py) and [trace build](../validation/gguf/trace_prefill.py). Runs used one slot, greedy decoding, no prefix reuse, Flash Attention, CPU-mapped per-layer embeddings, a 4,096-token batch and 2,048-token microbatches. Context was prompt length plus 2,048. Input preparation and model loading are excluded. The code excerpt used b13044's `ggml/src/ggml.c`. We checked both weight digests, the server, exact prompt IDs and output digests. The fresh packed Metal library has a different hash from the [archived benchmark](QWEN4_METALPORT.md#results-on-m5). Comparisons here use fresh controls. A second direct orders control ended at 23.55 s. Fixed run order and three repeats are suitable for diagnosis. They do not qualify a default change.
