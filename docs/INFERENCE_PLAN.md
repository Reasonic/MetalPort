# A plan for faster local inference in MetalPort

[Native engine implementation, examples and tests](NATIVE_ENGINE.md) · [Current engineering checklist](NATIVE_ENGINE.md#engineering-checklist)

**Lead model, set 29 December 2026: Muse Glimmer 1.5.** New work is chosen, tuned and tested on [Muse](#muse-glimmer-15) first. Qwen4 stays the benchmark against other engines.

- Compare both models with the competitors. A change for Muse must not slow Qwen4 down or change its scores in exact mode.
- Work that helps only mixture-of-experts models waits. Muse is dense, so it does not exercise the expert layers.
- Order, changed after [the study of Splash](SPLASH_MUSE.md): (1) the Neural Engine for prompts, which an M4 needs to match Splash, (2) INT8 inputs for Muse with the few very large columns calculated separately, tested and ready for fast mode, (3) the time per drafting cycle. The Neural Engine and a cheaper check work on the M4 Max since 30 December, as a build option.

**Next step for Qwen4, waiting** — Reduce target cost per accepted token. [Wider verification and session reuse](ENGINE_REUSE.md) show where extra work pays off. With free perfect proposals, the 16K diagnostic reached 88.0 generated tokens/s. Wider blocks slowed the 4K check. Prioritize reducing expert and projection time at widths four and eight before investing in a new predictor.

**Earlier results** — The [Q6 and Q8 verification tests](VERIFICATION_SCHEDULES.md) measured shape-based weight sharing and fewer barriers on four models. Keep the changes opt-in while collecting more complete-request timings. The [draft replay and Q5 trials](QWEN4_VERIFIER.md#four-row-q5-on-the-full-model) saved time on both long prompts. Removing the entire measured proposal cost at fixed acceptance would still leave the two runs below 64 generated tokens/s. Profile the remaining time by verification width, including target projections, sparse attention, recurrent state and rollback. Keep the same full-vocabulary target, direct answers and forced rejection checks.

[Compatibility checkpoint](../COMPATIBILITY_PLAN.md#what-remains-after-the-rtx-4070-tests) · [Research and sources](INFERENCE_RESEARCH.md) · [Existing runner](QWEN4_METALPORT.md) · [Recurrent replay experiment](QWEN4_REPLAY.md)

[Whole-request comparisons including Inferrax](../benchmarks/comparison/INFERENCE.md) · [Rust and Metal layer benchmark](../validation/rust_layer/README.md)

**Focus until 29 December 2026** — Reduce dense projection and MoE expert time with original implementations. Measure both full requests and the operations they exercise. The [paired FP8 results on M2](../validation/fp8_reuse/README.md) cover dense and routed operations with DeepSeek-R1 and V3 weights. The [M5 Qwen4 trials and fresh profiles](DENSE_EXPERT_TRIALS.md) measure whole requests separately.

**In the 0.34.0b1 beta** — Exact and fast mode, the faster exact prompt method for the M5, the M2 kernels, reasoning in its own field and server recovery. [Release notes](RELEASE_0.34.0b1.md)

## Muse Glimmer 1.5

**Required for benchmarking and advertising.** Use [Meta’s 30B dense model](https://research.meta.ai/blog/muse-glimmer-1-5) as the lead model, with Qwen4 as the benchmark for mixture-of-experts workloads. The [M5 Max scheduling-only comparison](M5_MAX_TRIALS.md#muse-glimmer-15-direct-generation) matched stock scores, text and tokens in 15/15 pairs. Savings of 0.11%, 0.07% and 0.25% at 2K, 16K and 32K fell below the 3% threshold. Hold all performance claims for Muse. Keep the existing Qwen4 targets and cross-model quality checks in place.

**Goal, set 30 December 2026: Muse Glimmer as fast as Splash, on the M5 MacBook and the M4 Max Mac Studio.** It replaces the goal of 27 December, "as fast as Splash or uzu on the M2 and M5".

| Mac | Compared with | Done when |
|---|---|---|
| M5, 32 GB | Splash 1.9.2 on this Mac, same Q4_K file and prompts. [uzu 0.7.6](INFERENCE_COMPARISONS.md#muse-glimmer-15-30b) with its own files; newer versions need macOS 27 | Prompt reading, generation and whole requests are at least equal, at 2K, 16K and on five everyday prompts. **State on 31 December:** reading 600 tokens/s against 554, whole request level (15.1 s against 14.9). Still behind: writing by 0 to 11%, the first token of a short question 0.60 s against 0.46. 16K not measured |
| M4 Max, 32 GPU cores, 36 GB | Splash 1.9.2 on this Mac, same file and prompts. **Reached in [the new fast mode](INFERENCE_COMPARISONS.md#muse-glimmer-15-30b), a build option:** reading 722 tokens/s against 515, a whole request 10.2 s against 12.0 (24.6 before). Writing and the first token of a short question are level | The same as for the M5 |
| M2, 16 GB | Neither runs there today: Splash needs an M3, uzu needs macOS 26.4 or 27, depending on its version. The Q4_K file does not fit, a 2-bit file should | At least as fast as every engine that runs there. Add uzu if it can run |

Two gaps to close: prompt arithmetic (dense layers) and drafting. Without drafting, memory speed limits generation to roughly 10 tokens/s on either Mac (calculated).

State on the evening of 27 December 2026, M5 with the Q4_K file, one run each unless noted, tokens/s:

| | Splash 1.9.2 | MetalPort | llama.cpp |
|---|---:|---:|---:|
| Prompt of 2K | 583 | 124 | 121 |
| Prompt of 16K | 544 | 123 | 121 |
| Generation after 2K, with drafting | 29.9 | 16.2 | 13.8 (default depth 3, not its best setting) |

- **Prompts:** `pair_walk()` in [`build_t_muse_prompt`](../validation/gguf/build_t_muse_prompt.py) reads 2K at 210 tokens/s (three runs in a row, prompt calculation only). It is exact: no differing bit in single products of 11 shapes, and equal score digests at 1, 33, 500, 2,048 and 4,101 tokens. It needs the matrix unit of the M5 and is on by itself only with macOS 26.
- **Drafting:** on the three prompts where both write the same text, MetalPort's draft needs about as many cycles as Splash's (20 against 20, 33 against 30, 17 against 18). The gap is time per cycle: about 180 ms or more against 126 to 138.

**Tests of 29 December 2026 on the M5**, trial builds, [details](SPLASH_MUSE.md#int8-inputs-tested-the-same-night):

- **Prompts:** `museMix` reads 2K at 277 tokens/s against 197 in exact mode, with perplexity +0.34% ± 0.11 on documents and +0.25% ± 0.10 on code. One input scale per token everywhere reaches 340 but costs 1.1 to 1.6%, so it stays out.
- **Prompts, 30 December:** [`museApartOnce`](SPLASH_MUSE.md#large-columns-apart-museapart) calculates the few columns with very large inputs separately and reads 2K at 311 tokens/s, `museMix` 266 on the same morning. Perplexity +0.14% ± 0.10 on documents and +0.34% ± 0.09 on code. A trial, not part of fast mode yet.
- **Drafting is level with llama.cpp**, not ahead: 25.3 tokens/s over six prompts against 25.6 with its depth set to 7 (one run each, same text). The table above used its default depth of 3.
- **Drafting in exact mode gains little on the M5:** 10.2 tokens/s against 8.4 without, llama.cpp 19.8 on the same three questions (one round). It checks drafted tokens with the one-token kernels, the only ones proven to keep the score bits.
- **Checks of 9 to 16 rows** in fast mode: 187 to 200 ms instead of 249 to 263, no measurable loss on the plain texts tested.

M2 with a 2-bit file: level with llama.cpp without drafting (three rounds). With drafting at the same depth of 7 it stays level: 11.1 against 11.2 tokens/s over six prompts (three passes, five runs each), whole requests 1.1% shorter in MetalPort, and the same tokens. Without drafting MetalPort reaches 6.1 tokens/s. Drafting changed the text from token 75 on one of the six prompts, so it belongs to fast mode with this file.

Decided on 27 December 2026:

- [x] Lossless one-token changes in exact and fast mode.
- [ ] The ranked output head in fast mode. Taken out again: repeated requests were often about 1.7 times slower. Exact mode shows the same slow state less often, so the cause is still open. The earlier gain of 19 to 23% on the M2 must not be quoted.
- [x] GPU prompt tiles in both modes on the M2. The version that also uses the CPU stays out of exact mode, because its exactness rests on undocumented behaviour. `build_modes --pair` puts it into a fast build, off by default until three rounds show at least 8% on the 9B and nothing slower (one round so far: 12% faster).
- [x] `pair_walk()` in both modes on the M5: 53, 57 and 55% more prompt tokens/s than stock at 2K in three rounds, whole requests of 23 to 24 s now take 17 to 18 s.
- [ ] Checks of 9 to 16 drafted rows: exact on the M2, in fast mode on the M5. The M5 kernel reads the packed weights with half-precision inputs. Measured on the whole model: 16 rows in 200 ms instead of 263, no loss in the perplexity test. Still to do: put it into the fast build. For 3 to 8 rows on the M5 no kernel beat stock.
- [x] Clean chat output, and reuse of the beginning that all chats share. Sharing is off by default since 0.34.0b1. Open: prove equal scores on more models and chips, then turn it on.

Tried and dropped on 27 December 2026, M5 with Muse Glimmer Q4_K:

| Idea | Why not |
|---|---|
| Flat INT8 (`build_t_muse_flat`) with one input scale per token in all layers | 340 tokens/s at 2K, but 1.1 to 1.6% more perplexity. Tested again on 29 December, because Meta trained this file with that rounding. Used only for gate and up it passes (`museMix`) |
| Fewer stages (`build_t_muse_lean`) | 66 and 61 ms against 45 and 41 |
| New kernels for checks of 3 to 8 rows | Best 0.78 and 0.75 ms against stock's 0.72 and 0.75 |
| INT8 with one scale per weight row, 16 rows | As fast as half inputs, but 0.5% error against 0.02% |
| Packed weights with half inputs for long prompts | 65 and 76 ms against stock's 57 and 61 |
| Skipping gated rows | At most 0.22% of the rows |
| Raising the CPU priority against slow requests on the M2 | Slow workers: 6 of 7 with it, 5 of 7 without |

**Neural Engine for long prompts, the focus since 30 December.** With the large columns apart it can take rows of our INT8 products: at most 0.02% error of its own, about 8 T products/s beside a busy GPU. One feed-forward layer on both chips is 1.20 to 1.23 times as fast, below the 1.35 we asked for, because the chips wait for each other. Next: less work between the products, then two halves of a prompt that overlap. See [the study of Splash](SPLASH_MUSE.md#m4-is-a-different-case).

**M4 is a target too, set 27 December 2026: at least on par with competitors.** First run on 30 December 2026, M4 Max with 32 GPU cores and macOS 26.5.1: `beta_check` passed its scores, tokens and server steps with Qwen3.5 0.8B Q4_K_M, plain and with `MP_M2_UNIT=1`. The PyTorch step was not run. Muse passed the same three steps there, after a missing start token in the reference answer was fixed. On an M5 with its matrix unit turned off, our M2 kernels bring the first token 12% earlier at 1,927 tokens and are level at 394 (9B). The M4 has no matrix unit, so the M5 gains do not carry over, and Splash runs on M3 and newer. Needed first: a switch for every kernel that is limited to the M2 without a measured reason, and a test plan of under an hour.

Every new path stays off on chips where it has not been tested.

- [x] **Pin the text checkpoint on the M5 Max.** Verified [INT4 Q4_K revision 916bf4e](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) at 15,686,273,440 bytes with SHA-256 `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`. The [direct benchmark](../validation/gguf/muse_direct.py) checks the stock server prefix, then runs identical workers against stock and lab libraries. Timing uses fresh 2K coding, 16K order analysis and 32K source prompts. No draft checkpoint is needed.
- [x] **Isolate numerical compatibility.** The [library swap test](M5_MAX_TRIALS.md#component-isolation-on-the-coding-input) reproduced the first-row score difference with the optimized Metal library alone. Replacing the graph runtime alone matched stock. The scheduling-only build changed the first command buffer boundary while retaining the original shader source. It matched the first score row, all retained scores and the generated text and tokens on the coding fixture. Exclude the combined Qwen4 library from Muse timing claims until the responsible operation is identified and corrected.

- [ ] **Verify the setup.** Use the [official GGUF release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) and pin the revision and checksum of `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`. Confirm that both MetalPort and an unmodified llama.cpp build support it. Record the exact builds, active kernels and any fallback. Disable speculative decoding on both sides. If either runtime cannot run the same checkpoint, record the blocker.
- [ ] **Measure the same work.** On the same Mac, match the input tokens, chat template, reasoning effort, KV precision, output length and cache state. Start with a coding task, then run fresh 16K and 32K prompts. Use at least five alternating pairs per workload. Record median time to first token, prompt and generation tokens/s, total seconds, variation and peak memory. Check greedy output and reference scores before claiming a gain. Keep image and video workloads separate from text results.
- [ ] **Prepare the public comparison.** Draft a short README entry and a promotional graphic using the verified results. Show both absolute times, the baseline, Mac chip and memory, model precision, workload size and a link to reproducible results with quality checks. Label each model separately. Claim a speedup only where paired timings exceed noise and pass the project’s quality checks. Keep drafts local until publication is authorized.

## Goals on the 10-core M5 with 32 GB

Use Qwen4-35B-A3B UD-IQ4_XS as the first test. The goal is a faster complete answer with the same model and output. These are [archived direct-generation measurements](QWEN4_METALPORT.md#results-on-m5) and engineering targets. The targets are unproven.

| Fresh request, 192 output tokens | Prompt tokens/s | Generated tokens/s | Time to first token | Wall time |
| --- | ---: | ---: | ---: | ---: |
| 16K orders, installed packed backend | 885.73 | 35.25 | 18.50 s | 23.95 s |
| 32K code, installed packed backend | 860.09 | 34.60 | 38.11 s | 43.62 s |
| 16K goal | 1,600 | 90 | ~10.24 s | ~12.36 s |

The estimate uses 16,384 / 1,600 plus 191 / 90 seconds, excluding loading, tokenization and additional overhead. At today's prompt speed, even an instantaneous decoder takes at least 18.50 s. Improving generation alone cannot reach the combined goal.

## 1. Establish the ceiling before building a predictor

Keep the same b13044 server, weight hashes, input IDs, flash attention, embedding placement, 4,096-token batches and 2,048-token microbatches. Start on fresh 16K orders with 192 generated tokens.

- [x] Record stock and packed direct generation. [Native multi-token prediction (MTP)](INFERENCE_BOTTLENECKS.md) covered depths 1, 2, 3 and 5, with recurrent replay checked separately at depth 3.
- [x] Restore both long greedy answers with depth-three MTP in the experimental server.
- [x] Check replay depths 1, 2, 3 and 5 on orders and code with the 65,536-row draft. All eight greedy answers matched direct generation for 1,024 tokens.
- [x] Check direct fallback on three smaller models with the draft options set.
- [ ] Repeat speculative generation on held-out models and workloads before changing any defaults.
- [x] [Check recorded continuations](QWEN4_VERIFIER.md) at block sizes 1, 2, 3, 4, 6 and 8. Include scoring, synchronization, state updates and commit. Force rejection at every guess position in separate correctness runs.
- [x] Capture the [packed prompt trace](INFERENCE_BOTTLENECKS.md#where-the-gpu-spends-time), direct request latency, native draft counters, target cycle times, peak process memory and system swap.
- [x] Reproduce both long-answer divergences without a predictor, replay the original prompt boundaries and compare every retained vocabulary score after seven forced rejections on each fixture.
- [x] Attribute the [prompt, draft catch-up and verification graphs](QWEN4_VERIFIER.md#where-the-verifier-spends-time). Check CPU indexing and FP32 hashes for tiled copies.
- [x] Screen five alternatives for sharing quantized weights across verification columns. Check the selected Q6 projection against all retained scores after seven forced rejections on each long input.
- [x] Record actual expert overlap on all three fixtures. Test output-row scheduling and using idle lanes for Q4. Reject the Q5 unroll that changed scores.
- [x] Skip eligible replay transposes in the convolution, preserve history and verify all retained vocabulary scores at width four on the two long inputs.
- [x] Separate expert pairing from row width. Compare all long-prompt scores to direct generation and ten saved state hashes to the prior verifier.
- [x] Compare twelve gate, up and SwiGLU schedules. Check all retained scores and ten state hashes for the interleaved candidate with the 32-query attention grid.
- [x] Compare grouped prompt grids, mask compaction and head scheduling. Repeat four larger attention cases in alternating order.
- [x] Test gate, up, SwiGLU, down and weighted summation together in the model’s graph order. Measure the down projection separately.
- [x] Compare dense prompt weight reuse and six shared-memory row spacings. Test the combined build against every retained long-prompt score, with matching server trace volume.
- [x] Separate the expert and dense changes in two orders on fresh servers. The expert-only mean saving was under 0.5%.
- [x] Test output-free draft graph pruning, fix allocation growth across consecutive batches, and verify the direct fallback on three other model families.
- [x] Screen seven Q5 and Q6 row schedules and verify fallback shapes and unmasked target coverage.
- [x] Run the four-row Q5 kernel through both long score audits and live server requests.
- [ ] Repeat the replay and four-row Q5 pairs in reverse order. Meet the release criteria below before changing defaults.
- [x] Screen longer prompt groups of 80, 96 and 128 tokens on both uniform and skewed routing. Retain 64 for the live comparison.
- [ ] Repeat the combined verifier on independent prompts and measure state correction separately. Resolve the compute-buffer warning before considering a new default.
- [ ] Isolate recurrent state restoration from subsequent GPU execution. Check internal state at each rejection before testing longer continuations and additional models.

**Decision rule** — At 90 tokens/s the cycle budget is 11.11 ms per committed token. With four committed tokens that allows 44.44 ms for everything. In the [older stock run](../evidence/qwen4/native-mtp-budget.json) the 16K cycle took 81.75 ms, of which 25.17 ms was drafting. The other 56.58 ms already exceeded that run's 45.15 ms budget. The [updated real-request estimates](QWEN4_VERIFIER.md#screening-on-fresh-requests) include the Q8 pair verifier and draft-only shortlist. At the observed acceptance and proposal cost, remaining work would need to run about 2.09× faster on orders and 2.93× faster on code.

If even perfect proposals miss 90, fix verification first. If verification fits and drafting dominates, reduce proposal cost. If acceptance is low, test alternative proposals. If setup consumes the savings, keep direct generation for that workload.

## 2. Build two reusable execution paths

- [x] Measure [Q5_K token pairs, IQ4_XS gate sharing, Q4_K two-way and four-way down projections and Q6_K load order](WEIGHT_REUSE.md). Keep the measured Q5 candidate opt-in and retain the existing default.
- [x] Test [shared routing across gate, up, SwiGLU and down](JOINT_EXPERTS.md) for prompt processing and short verification. Keep the combined schedule experimental.
- [x] [Profile dense projections, attention and routed experts](COMPONENT_PROFILE.md) on a fresh long request and test Q5_K lane and tile layouts.
- [x] Compare [lossless Q5 layouts, mixed Q5/Q6 dispatch and joint scheduling](PROJECTION_SEARCH.md) across prompt and verification shapes and real requests.
- [x] Test [shared activations, lossless weight layouts, graph planning and first-row reuse](SHARED_PROJECTIONS.md) with full score checks. Keep these paths experimental.
- [x] Test [precomputed weight panels, eight-way reuse and on-chip Q8_0 streaming](DENSE_PANELS.md) on independent matrix shapes and paired model requests.
- [x] Compare [Rust command replay and fused K/V conversion](../validation/rust_layer/README.md) against the packed b13044 backend. All 15 cases matched exactly. Only two SmolLM2 cases cleared the speed screen.
- [ ] Require repeatable end-to-end gains on independent fresh requests before enabling a dense schedule by default.

| Work | First experiment | How to decide |
| --- | --- | --- |
| Fresh prompts | Use the trace to select dense projections, routed experts or attention. Pack the existing quantized bits and scales once in bounded, memory-mapped tiles. Group work by actual expert load and avoid intermediate copies. | Count conversion, cold start and steady-state cost separately. Reject extra swap, changed quantization or slower complete requests. |
| Short verification blocks | Share weight reads across tokens routed to the same expert. Batch dense projections, keep target scoring on GPU and commit only the accepted prefix. Preserve the model's reduction order and recurrent, convolution, attention and indexer state. | Recheck ideal and real proposals at every size. Require exact continuation after partial rejection and fallback. |

Dispatch by device capabilities, model features, tensor layout and measured shape. Keep an explicit direct path for unsupported cases. Avoid a second full model copy. Stop work on any kernel whose improvement disappears in a complete request.

## 3. Add interchangeable proposal sources

- [x] Give each source a common interface to propose token IDs, commit a prefix and discard the rest. Only the main model may accept a token. Start greedy. Always score the full target vocabulary.
- [x] Test native MTP with 16K, 32K and 64K draft-only vocabulary prefixes. A contiguous prefix avoids a gather. Measure the effect of delayed draft history independently with the 64K prefix. The main model reads every prompt token.
- [x] Repeat the orders result in [five alternating pairs](QWEN4_VERIFIER.md#five-alternating-pairs-on-16k-orders) and check a [separate multilingual request](QWEN4_VERIFIER.md#a-multilingual-check). Median paired savings were 10.1% on orders, and direct generation finished first on the multilingual task.
- [ ] Check whether a prompt-selected shortlist pays off across languages and output lengths. Count tokens outside the draft prefix. Never use recorded continuation IDs to select a shortlist for a request.
- [x] Screen a causal suffix lookup on orders and code. The best coverage on these fixtures was 1.31 committed tokens per cycle.
- [x] Check suffix lookup on [repeated tool-call text and edited endings](ENGINE_REUSE.md) on three models. The lookup path is opt-in. These tests cover text generation, excluding execution of tools.
- [x] Add [measured proposal depth selection](NATIVE_ENGINE.md#choosing-a-faster-path) for fresh requests. Keep direct as the fallback when no depth qualifies.
- [ ] Select depth, including zero, from observed time per committed token and expected remaining answer length. Reset on workload changes. Charge misses, retries, setup and rollback to the candidate.
- [ ] Consider training an independent parallel predictor only if the measured verifier has room and both simpler approaches fail to use it. Require a documented training-data license and separate validation per target family. Exclude Splash code and services. The Apache-2.0 [DFlash2 draft](DFLASH2.md) is approved for an optional trial.

## 4. Make repeated work faster without inflating prompt numbers

- [x] Implement a private session cache with exact token and batch-boundary matching, an explicit byte budget and separate fresh and reused token counts.
- [x] Check [reuse during verification](ENGINE_REUSE.md) on dense, hybrid and mixture-of-experts models. Compare retained scores, text and token IDs on empty and warm requests.
- [x] Check edited endings, session reset, mode changes, insufficient budget, direct cache eviction and cancellation.
- [ ] Test deeper edits that change batch boundaries and mixed multi-turn workloads with frequent evictions. Measure first-use costs and the fraction of requests that benefit.
- [ ] Require complete state and independent validation for each new proposal plugin. Keep shared-service prefix caching disabled.

## 5. Proposed release criteria

1. **Correctness** — Match every greedy output ID and text against direct generation, including warmups. Check state and subsequent tokens after every rollback position, mixed lengths and end-of-sequence. Never drop target experts or tokens. Keep sampling on the baseline until exact acceptance and correction have independent distribution tests.
2. **Transfer** — Test 4K, 16K and 32K prompts with 64, 192 and 1,024 outputs where context permits. Include unseen chat, reasoning, multilingual, JSON and code. Exercise Qwen3.5, Qwen2.5 and SmolLM2 at supported lengths to check hybrid, dense and no-head behavior. Keep tuning and evaluation prompts separate.
3. **Speed** — Alternate candidate and control order after warmup. Collect at least five timed pairs per reported workload. Report medians, spread, first-token latency, generation speed, total time and memory. Propose a default only for a validated workload class with at least 3% median end-to-end savings beyond run variation and no repeatable regression above 5% on a covered case. Retest noisy results. Otherwise keep the baseline.
4. **Reproducibility** — Save settings, build and weight hashes, prompt IDs for redistributable fixtures, output digests, per-run timings and fallback reasons. Label synthetic bounds, kernel timings, warm reuse and fresh model results separately. Publish measured gains only for tested hardware.

See the [matched verification sweep](QWEN4_VERIFIER.md#verification-budget-with-the-servers-prompt-batches) and [packed prompt profile](INFERENCE_BOTTLENECKS.md#where-the-gpu-spends-time).
