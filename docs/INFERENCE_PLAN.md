# A plan for faster local inference in MetalPort

**Proposed next step** — The [fresh M5 profile and longer-answer checks](INFERENCE_BOTTLENECKS.md) point to quantized projections as the first shared optimization. Measure how fast the main model can check several recorded tokens at once before investing in a predictor. Keep direct generation enabled while longer answers diverge.

[Compatibility checkpoint](../COMPATIBILITY_PLAN.md#what-remains-after-the-rtx-4070-tests) · [Research and sources](INFERENCE_RESEARCH.md) · [Existing runner](QWEN4_METALPORT.md) · [Recurrent replay experiment](QWEN4_REPLAY.md)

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

- [ ] Record stock and packed direct generation. Compare the packed backend with Qwen's native multi-token prediction (MTP) head at depths 1, 2, 3 and 5, with and without the validated recurrent replay path. Depth 0 is direct generation.
- [ ] Feed previously recorded correct continuations to the target at block sizes 1, 2, 3, 4, 6 and 8. Include scoring, synchronization, state updates and commit. Report this as an idealized, zero-proposal-cost bound only. Force rejection at every offset in separate correctness runs.
- [ ] Measure prompt setup, first-token latency, actual draft cost, verification, state restoration, synchronization, committed tokens per cycle, peak memory, swap and end-to-end time. Capture a new GPU trace of the packed prompt path.

**Decision rule** — At 90 tokens/s the cycle budget is 11.11 ms per committed token. With four committed tokens that allows 44.44 ms for everything. In the [older stock run](../evidence/qwen4/native-mtp-budget.json) the 16K cycle took 81.75 ms, of which 25.17 ms was drafting. The other 56.58 ms already exceeded that run's 45.15 ms budget. Recompute on the packed backend before using these figures to choose a design.

If even perfect proposals miss 90, fix verification first. If verification fits and drafting dominates, reduce proposal cost. If acceptance is low, test alternative proposals. If setup consumes the savings, keep direct generation for that workload.

## 2. Build two reusable execution paths

| Work | First experiment | How to decide |
| --- | --- | --- |
| Fresh prompts | Use the trace to select dense projections, routed experts or attention. Pack the existing quantized bits and scales once in bounded, memory-mapped tiles. Group work by actual expert load and avoid intermediate copies. | Count conversion, cold start and steady-state cost separately. Reject extra swap, changed quantization or slower complete requests. |
| Short verification blocks | Share weight reads across tokens routed to the same expert. Batch dense projections, keep target scoring on GPU and commit only the accepted prefix. Preserve the model's reduction order and recurrent, convolution, attention and indexer state. | Recheck ideal and real proposals at every size. Require exact continuation after partial rejection and fallback. |

Dispatch by device capabilities, model features, tensor layout and measured shape. Keep an explicit direct path for unsupported cases. Avoid a second full model copy. Stop work on any kernel whose improvement disappears in a complete request.

## 3. Add interchangeable proposal sources

- [ ] Give each source a common interface to propose token IDs, commit a prefix and discard the rest. Only the main model may accept a token. Start greedy. Always score the full target vocabulary.
- [ ] Try the native MTP head first. Test 16K, 32K and 64K draft-only vocabulary shortlists, including selection and gather time. Measure delayed or bounded draft history independently. The main model reads every prompt token.
- [ ] Add a training-free suffix lookup over the current request for code edits, repeated tool calls and models without an MTP head. Benchmark on repetitive and nonrepetitive data.
- [ ] Select depth, including zero, from observed time per committed token and expected remaining answer length. Reset on workload changes. Charge misses, retries, setup and rollback to the candidate.
- [ ] Consider training an independent parallel predictor only if the measured verifier has room and both simpler approaches fail to use it. Require a documented training-data license and separate validation per target family. Exclude Splash code, DFlash2, its weights and its services.

## 4. Make repeated work faster without inflating prompt numbers

Offer opt-in, memory-capped prefix reuse. Match exact token IDs, model and adapter hashes, runtime configuration, positions and session identity. Save all state needed to resume hybrid models. Invalidate incompatible entries. Check full hits, partial hits, eviction, cancellation, branching and isolation across sessions. Validate reuse plus speculation independently because [prior combined tests](QWEN4_30_ROUNDS.md#rounds-5360-repeated-questions) showed mismatches. Report fresh tokens, reused tokens and wall time separately.

## 5. Proposed release criteria

1. **Correctness** — Match every greedy output ID and text against direct generation, including warmups. Check state and subsequent tokens after every rollback position, mixed lengths and end-of-sequence. Never drop target experts or tokens. Keep sampling on the baseline until exact acceptance and correction have independent distribution tests.
2. **Transfer** — Test 4K, 16K and 32K prompts with 64, 192 and 1,024 outputs where context permits. Include unseen chat, reasoning, multilingual, JSON and code. Exercise Qwen3.5, Qwen2.5 and SmolLM2 at supported lengths to check hybrid, dense and no-head behavior. Keep tuning and evaluation prompts separate.
3. **Speed** — Alternate candidate and control order after warmup. Collect at least five timed pairs per reported workload. Report medians, spread, first-token latency, generation speed, total time and memory. Propose a default only for a validated workload class with at least 3% median end-to-end savings beyond run variation and no repeatable regression above 5% on a covered case. Retest noisy results. Otherwise keep the baseline.
4. **Reproducibility** — Save settings, build and weight hashes, prompt IDs for redistributable fixtures, output digests, per-run timings and fallback reasons. Label synthetic bounds, kernel timings, warm reuse and fresh model results separately. Publish measured gains only for tested hardware.

The first deliverable is a table of verified tokens per cycle and time spent in each phase, plus the packed prompt trace. That table determines the next implementation task.
