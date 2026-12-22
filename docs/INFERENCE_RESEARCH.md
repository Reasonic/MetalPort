# What could make MetalPort inference substantially faster?

**Start with the verifier that checks several predicted tokens together.** Pair it with Qwen4's own multi-token prediction (MTP) head. In parallel, pursue a separate path for fresh prompts. For repeated work on one document, make exact prefix reuse easy to use. These are proposals based on archived runs and published research. No new inference speeds are claimed here.

## The budget on this M5

The [installed packed backend](QWEN4_METALPORT.md#results-on-m5) processed a fresh 16,384-token order analysis at 885.73 prompt tokens/s and 35.25 generated tokens/s. The first token took 18.50 s and the whole 192-token answer took 23.95 s. The 32,768-token code request took 38.11 s to first token and 43.62 s overall. Both used the same UD-IQ4_XS model on the 10-core GPU M5 with 32 GB.

| 16K orders, 192 output tokens | Current time | Time at the goal | Required reduction |
| --- | ---: | ---: | ---: |
| Prompt at 1,600 tokens/s | 18.50 s | 10.24 s | 45% |
| Remaining 191 tokens at 90 tokens/s | ~5.42 s | 2.12 s | 61% |

Even an instantaneous decoder would leave 18.50 s for this request. At 90 generated tokens/s with today's prompt processing, the estimate is 20.62 s. Reaching both goals would put it near 12.36 s before extra overhead. Estimates use separate medians, exclude loading and tokenization and assume an unchanged prompt path.

### What limits speculative decoding?

[Qwen's model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) describes its native predictor. The [pinned GGUF revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/commit/400b9113d44de8dfb8541a690aebbeaf8f597d3b) is the official MTP update. The installed runner currently uses direct generation. [Earlier experiments](QWEN4_30_ROUNDS.md#rounds-3752-fresh-4k-prompts) tested the native head using stock llama.cpp b13044, **before** the packed backend. The rates below cannot be added to the packed results.

| Native MTP, up to five guesses | 4K orders | 16K orders |
| --- | ---: | ---: |
| Accepted proposals per timed request | 153/185 | 144/231 |
| Median generated tokens/s | 63.67 | 50.08 |
| Mean observed cycle | 81.21 ms | 81.75 ms |
| Time in proposal generation | 24.57 ms | 25.17 ms |
| Remaining time per cycle | 56.64 ms | 56.58 ms |
| Budget at 90 tokens/s with the same cycles per request | 57.36 ms | 45.15 ms |

[Timing breakdown and calculation inputs](../evidence/qwen4/native-mtp-budget.json) · [4K control](../evidence/qwen4/iq4-60-4k.json) · [16K control](../evidence/qwen4/iq4-60-16k.json)

We excluded the warmup and differenced consecutive cumulative server counters for generated drafts and the middle field of `dur(b,g,a)`. We divided total decode milliseconds by total cycles across three runs. Remaining time includes target verification, state handling, sampling and other overhead. It is a wall-time estimate. At 16K, removing all proposal time while leaving the remaining cost and acceptance unchanged would give about **72 tokens/s**. The 90 target needs cheaper verification, more useful tokens per check, or both. At the observed 16K acceptance, an illustrative budget is 10 ms for proposals and 35 ms for everything else.

The five-token configuration finished 4K in 10.40 s versus 12.24 s for the initial plain control. It finished 16K in 41.80 s versus 40.93 s for the initial plain control. Microbatch sizes differed, so the timing gap cannot be assigned to the head alone. The [short chat tests](QWEN4_30_ROUNDS.md#short-chat-prompts) favored a two-token configuration. A [separate Qwen4 deployment study](https://arxiv.org/abs/2612.17856) also found that the benefits varied across runtimes. Its H100 figures are not M5 predictions.

## Experiments in recommended order

### 1. Build a fast path for checking short blocks

**High priority for generation, reusable across predictors.** Start with a chain of proposed tokens. Measure blocks of 1, 2, 3, 4, 6 and 8 positions. Profile attention, recurrent state, expert loads, output projection, token selection and CPU waits separately. Try grouping positions routed to the same expert, loading its quantized weights together and returning outputs in the model's original reduction order. Keep greedy selection on the GPU where possible and transfer only selected IDs and necessary metadata. Test the first mismatch, all accepted, early end, and multiple consecutive rollbacks.

The [independent replay tests](QWEN4_REPLAY.md) already handle accepted recurrent history. They sped up the 2,048-token operation 3.31× but barely moved the four-token case. Measure real verification blocks before investing in more replay work. [Research on sparse MoE verification](https://arxiv.org/abs/2610.38981) suggests profiling expert overlap and achieved bandwidth together. Keep every expert selected by the target.

### 2. Couple native prediction to a cost-based controller

**No training required on compatible checkpoints.** First compare packed direct generation against packed plus native MTP, with and without the experimental replay backend. Try zero, one, two, three and five guesses, holding all other settings fixed. Choose depth from recent accepted lengths, measured block cost and the output budget. Fall back to direct generation when the predicted time saving falls below the extra cost. Never skip target checks. See [Cascade](https://arxiv.org/abs/2506.20675) and [EVICT](https://arxiv.org/abs/2605.00342).

Treat prompt preparation as a separate decision. Test delaying the predictor until generation or preparing only a bounded portion of its history with correct position IDs. Test against a full-history predictor. The main model must consume the entire prompt. [Windowed-MTP](https://arxiv.org/abs/2607.21535) reports benefits at much longer contexts. First check how much the local head already limits through its sparse indexer. A smaller window could lose more accepted tokens than it saves.

### 3. Give the predictor a smaller vocabulary

**A concrete way to reduce the 25 ms proposal cost.** The [native MTP graph](https://github.com/ggml-org/llama.cpp/blob/b13044/src/models/qwen4exp.cpp) uses the main output matrix. The local GGUF has 248,320 rows of 2,048 values, stored as 417,177,600 bytes in Q6_K. A 32,768-row shortlist represents 55,050,240 bytes of weights, about 87% fewer candidate bytes per projection. Actual memory traffic and speed must be measured.

Start with a contiguous shortlist of frequent tokens plus prompt identifiers, recent output and necessary special tokens. Compare 16K, 32K and 64K candidates. Reuse row mappings across the request and include selection and gathering costs. Only the proposer sees the shortlist. The target still scores the entire vocabulary. Stress rare names, code, numbers and non-English text. [FR-Spec](https://arxiv.org/abs/2502.14856) supports frequency ranking and [DynaSpec](https://arxiv.org/abs/2510.13847) motivates a later learned selector.

### 4. Compile a separate execution plan for fresh prompts

**Highest priority for the 1,600 prompt tokens/s goal.** The earlier [32K sampled GPU trace](../evidence/qwen4/iq4-trace-32k.json) attributed about 29.5% to dense matrix multiplication, 13.8% to routed gate/up work, 8.2% to routed down projections, 17.7% to attention and 7.7% to recurrent updates with adjacent operations. A twofold improvement across those groups would remove about 38.5% of sampled time, still short of the 46% required at 32K. Refresh the trace on the current backend before prioritizing kernels.

MetalPort already uses Metal tensor operations. The new work is a reusable execution plan that packs existing quantized bits and scales into GPU-friendly tiles once, groups expert work by actual token count, and keeps intermediate tensors local across operations. Use a bounded, memory-mapped packed representation instead of duplicating the entire model. Measure cold conversion, steady-state wall time, peak memory, swap and exact output separately. [Temporary weight expansion was slower](QWEN4_JOINT.md). Avoid repeating that experiment.

[BaseRT on M5 Pro](https://arxiv.org/abs/2607.19438) motivates distinct prompt and decode paths. [ScatterMoE](https://arxiv.org/abs/2403.08245) motivates reducing padding and data movement. Check actual device and SDK support before using [newer quantized Metal formats](https://developer.apple.com/metal/whats-new/). Do not silently change the target quantization.

### 5. Keep exact reusable document and conversation state

**Best near-term user experience for repeated work.** Offer an opt-in persistent session. Store token-aligned checkpoints containing attention keys and values, recurrent and convolution state, indexer state, positions and token history. Key by exact token prefix, weights, adapters, runtime settings and session. Use a memory cap and isolate users. Fall back to a fresh run on an incompatible state.

The [earlier three-question 16K test](QWEN4_30_ROUNDS.md#rounds-5360-repeated-questions) went from 122.60 s to 54.64 s, including the first read. All three answers matched. Some 4K combinations of reuse and native prediction matched only two of three answers, so validate the combination independently. [Marconi](https://arxiv.org/abs/2411.19379) addresses hybrid recurrent caches and [RadixAttention](https://arxiv.org/abs/2312.07104) addresses prefix sharing. Report reused tokens separately from fresh prompt speed.

### 6. Add a predictor that learns from the current request without training

For code revisions, structured JSON and repeated tool calls, index prompt and previously emitted token sequences. Predict continuations of the longest useful matching suffix. Use recent target candidates when repetition is weak. Charge the cost of obtaining those candidates. Start with a single chain and disable the predictor quickly if matches are scarce. This works with models that have no MTP head. See [SuffixDecoding](https://arxiv.org/abs/2411.04975) and [Token Recycling](https://arxiv.org/abs/2408.08696).

### 7. Train an independent parallel predictor if the measurements justify it

**Highest research upside and highest investment.** Try a small network that reads the latest target features and proposes several positions in one pass. Compare a last-position design against a few selected layer features. Reuse compatible target attention state if available. Avoid building another full prompt cache. [EAGLE-3](https://arxiv.org/abs/2503.01840) motivates feature fusion and [H-Spec](https://arxiv.org/abs/2609.24197) explores parallel proposals without a separate draft KV cache.

Use independently written code, permitted training data and a documented model provenance record. The inference interface can be shared across architectures. Expect separate learned weights or adapters per target family. Before training, feed recorded correct continuations through the verifier as an idealized upper bound. If even perfect free proposals cannot reach the desired throughput at useful block sizes, improve verification first. Never report that synthetic bound as model throughput.

## The first experiment to run

Use the current packed backend with 4,096-token batches and 2,048-token microbatches. First compare direct generation, native MTP and native MTP plus recurrent replay. Then run the idealized verifier test at each block size. Record the number of accepted tokens, time spent proposing, verification and state costs, first-token latency and total wall time.

At **16K with 192 output tokens**, going from 35.25 to 50 generated tokens/s saves about **1.60 seconds** after the first token. If activating the predictor delays the first token by more than that, it loses on this workload. With 1,024 output tokens the same rate change saves about 8.56 seconds. This is a planning calculation using assumed rates. A controller should use measured values for each model and prompt length.

- If replay removes the prompt penalty but checking blocks still dominates, prioritize the short-block Metal path.
- If the main cost is producing guesses, benchmark the shortlist and bounded history first.
- If good guesses are cheap but rarely accepted, compare suffix proposals against the native predictor. Consider training only after measuring the remaining gap.

## Acceptance criteria

1. Freeze the same weights, quantization, token IDs, cache state and output length. Compare against both stock and the current packed backend. Time fresh and reused prompts separately, plus cold start and steady-state runs.
2. Start with 4K, 16K and 32K orders and code, then test unseen chat, reasoning, multilingual and JSON inputs. Vary output length from short replies to 1,024 tokens. Use the same prompts across lengths where possible. Alternate build order, warm up, run at least five timed repeats and report medians and variation.
3. Require identical greedy IDs and text, including after rollback. Test state equivalence by continuing from accepted prefixes. For sampling, implement [distribution-preserving acceptance and correction](https://arxiv.org/abs/2211.17192) and test distributions separately. Exact greedy agreement alone does not establish sampling correctness.
4. Test a second hybrid, a dense model and a model without native MTP. Keep unsupported combinations on the existing path. Require a repeatable end-to-end win before changing any default. Count setup time, cache misses, failed proposals and fallback cost.
5. Keep target-side token dropping, expert pruning, lower-precision target weights and approximate acceptance outside this quality-preserving track. Published speedups vary by hardware and workload, including [negative results on Apple Silicon](https://arxiv.org/abs/2610.31479).
