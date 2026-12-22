# How fast can the M5 verify a block of Qwen4 tokens?

**Qwen4 finished a 16K orders request 10.1% sooner** with three guesses and a smaller draft vocabulary. [Five alternating pairs](#five-alternating-pairs-on-16k-orders) matched every output ID and the text. The first token arrived later and [32K code](#screening-on-fresh-requests) showed no end-to-end gain. Direct generation remains the default.

The target-only experiment asks how much time the model has left for guessing after it checks a block. The [overnight profile](INFERENCE_BOTTLENECKS.md) measured native multi-token prediction. Here we supply correct guesses for free. This removes drafting, real misses and most recovery costs. **These rates cannot be quoted as generation performance.**

## Setup

The [local probe](../validation/gguf/verify_blocks.cpp) uses b13044's C API with the packed Metal library, identical UD-IQ4_XS shards, CPU-mapped per-layer embeddings, Flash Attention, a 4,096-token batch and 2,048-token microbatches on one 10-core M5 with 32 GB. The [reproduction steps](../validation/gguf/README.md#target-only-verification-and-short-projections) include both direct controls. Model loading and prompt preparation are excluded. No model, predictor or weights were added.

Fresh stock and packed server controls produced matching input IDs, 192 output IDs and text on the 16,384-token synthetic orders task. They took 41.83 and 23.75 seconds respectively in a single control pass. Use the [paired benchmark](QWEN4_METALPORT.md#results-on-m5) for published performance comparisons.

For each trial we cleared the model's memory, processed the entire prompt and checked the first token. The short sweep reserved seven rollback slots even at width one to keep the state machinery fixed. Each block of width W scores one pending token and up to W−1 known guesses. Target selection uses all vocabulary logits. The last block is shortened to end at exactly 192 tokens. Time per cycle includes host dispatch, synchronization, greedy selection and a check on the committed position. The wait includes GPU computation, so it cannot be counted separately as avoidable synchronization overhead.

## Decision criteria

A 90 token/s decoder has 2,122.22 ms to emit 191 tokens after the first. Subtract the measured target time and divide by the actual cycle count. Positive time is the most that remains for a proposal source and any additional work at perfect acceptance. A negative result means this block size already misses the budget.

A useful predictor would need to fit inside that budget **and** supply enough correct guesses. Use measured accepted tokens per cycle and full answer time when comparing real candidates. The overhead of preparing speculative state matters even if the target scores quickly. The [earlier long-answer failure](INFERENCE_BOTTLENECKS.md#longer-answers-and-the-quality-gate) motivates the exact score checks below. The speed and transfer gates still apply.

## Verification budget with the server's prompt batches

The [matched sweep](../evidence/qwen4/verification-aligned.json) accounts for 191 post-first tokens per trial. Width four was timed twice. Other widths had one timed trial each. Rates use median time and include the short final block. This is the packed control with free known guesses on a short answer. Its longer answers fail the quality gate below.

| Width | Cycles | Tokens per cycle | Target time per cycle | Target-only tokens/s | Balance at 90 tokens/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 191 | 1.00 | 29.41 ms | 34.01 | −18.30 ms |
| 2 | 96 | 1.99 | 36.24 ms | 54.90 | −14.13 ms |
| 3 | 64 | 2.98 | 41.68 ms | 71.60 | −8.52 ms |
| 4 | 48 | 3.98 | 46.84 ms | 84.95 | −2.63 ms |
| 6 | 32 | 5.97 | 57.08 ms | 104.56 | +9.24 ms |
| 8 | 24 | 7.96 | 68.41 ms | 116.34 | +20.02 ms |

Width eight requires 6.16 committed tokens per cycle with free proposals or 6.61 with 5 ms of extra work. The earlier native head took 15.21 ms to draft just three guesses. It cannot be assumed to supply seven for the same cost. Width eight also took 23.11 s to process the prompt, bringing its target-only duration to about 24.75 s. This is already longer than the fresh direct control at 23.75 s. The four-row replay experiment addresses part of this setup cost.

## Rejection checks

All **18 of 18** rejection positions across widths 2, 3, 4, 6 and 8 passed. For each width the probe replaced a guess with a different token at each possible offset in successive cycles. It discarded the rejected suffix, verified the cache's last committed position, and checked the replacement and every subsequent greedy ID against direct generation. No mismatches occurred across the 12 matched trials. This tests continued behavior on a short fixture. It does not prove equality of internal tensors, repeated rejection at arbitrary positions, or correctness past the earlier long-answer divergences.

Peak process RSS in the [older uniform-batch sweep](../evidence/qwen4/verification-target.json) was 18.04 GiB. System-wide swap used went from 13,179 to 16,360 MiB. These numbers cover different resources and other processes were active. The forced width-four request took 46.34 s for prefill, roughly twice the usual 23 s in rollback mode. Its timing and those of every other forced trial are excluded from the idealized budget. The first width-six sample overlapped a local CPU build. The [6, 8, 8, 6 repeat](../evidence/qwen4/verification-post-sweep.json) after the first render matched 192 IDs each time. The two width-eight passes reached 118.2 and 116.9 target-only tokens/s. Both this repeat and the original sweep used uniform 4,096-token prompt batches. They are historical measurements. The current probe requires the server’s exact boundaries after the long-answer check exposed a difference.

## Projection layout experiment

The M5 dispatch log showed the short Q5_K and Q8_0 projections already use a matrix kernel that shares weight loads across up to eight tokens. The [experimental builder](../validation/gguf/build_short_blocks.py) instead varies how many output rows share the activation reads. It requests 8, 16 or 32 rows per group, retaining the existing reduction split and the original dispatch if the thread or shared-memory limit would be exceeded.

All three builds produced the same FP32 hashes as the packed control for **36 shapes in four alternating rounds**. This includes unmodified fallback shapes. Another renderer overlapped the screen. The control alone ranged from 1.09 to 2.98 ms on the large width-eight Q5_K case and 0.49 to 1.85 ms on Q8_0. The [raw screen](../evidence/qwen4/verification-projections.json) supports correctness only. No layout was promoted.


## Results after the render

All three [short projection candidates](../evidence/qwen4/verification-post-short.json) matched the packed reference on all 36 shapes across four rounds, including tails. The 16-row layout reduced the large Q5_K projection from 1.339 to 1.170 ms at width six and from 1.317 to 1.194 ms at width eight. It was slower on the corresponding Q8_0 projections. We restricted that experiment to eligible Q5_K operations.

The [long prompt screen](../evidence/qwen4/verification-post-long.json) matched all 14 shapes in all four rounds. Increasing Q5_K depth from 64 to 128 raised the large projection from 8.14 to 8.52 ms. A 64-element Q8_0 slice reduced two narrow projections from 0.867 to 0.658 ms and 1.321 to 1.131 ms. The [combined build](../validation/gguf/build_verify_candidate.py) tests only narrow Q8_0 projections, the short Q5_K change and four-row recurrent replay. These numbers are isolated kernel medians.

## Long-answer quality gate

A first attempt at replaying the 16K prompt in uniform 4,096-token batches changed token 245 **even in direct mode**. The actual server ended batches at 4,096, 8,192, 12,288, 14,332, 16,380 and 16,384. Recording and replaying these positions restored all 1,024 direct decisions. The quality audit rejects different batch boundaries. It records scores around the known divergence and at the first changed decision. After a mismatch it feeds recorded tokens solely for diagnosis.

On [16K orders](../evidence/qwen4/verification-state16.json) the direct decision at output position 674 had a margin of only 0.00605. Four- and eight-token blocks picked a different winner by 0.02122 and 0.05431 respectively. Both had perfect guesses and zero rejections. Forced rejections at all seven positions still produced the width-eight decision at 674. Scoring just the retained prefixes without any rejection moved the first failure to 694. The backend serialized different bytes after these two paths. They process different block widths and can retain different history, so this alone cannot establish a rollback bug.

The [32K code audit](../evidence/qwen4/verification-state32.json) confirms that checking one known failure position is insufficient. Each cell below shows the **first changed token** against the server's direct 1,024-token answer. The direct C++ probes also matched the earlier server answer hashes. A fresh direct 32K code control ran at 863.36 prompt and 34.02 generated tokens/s in one pass. We excluded the timing of the 16K server control because it coincided with other work.

| Input | Direct | Width 4 | Width 8 | Width 8 with rejections | Retained prefixes only |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16K orders | All exact | 674 | 674 | 674 | 694 |
| 32K code | All exact | 382 | 760 | 760 | 441 |

Direct mode reserves zero rollback slots. The other passes reserve three or seven. The width-eight trials with and without rejections diverged at the same position on each workload. This reproduces the failures without an active proposer. It leaves multiple possible contributors, including state layout, floating-point reductions and the changing batch dimensions. Only direct generation passes both long controls with the original projection dispatch.

## Can the prompt itself supply guesses?

A [causal suffix lookup](../validation/gguf/suffix_probe.py) indexed only previously seen tokens, starting with the prompt and the first answer token. It tested five minimum match lengths and three maximum block widths. The [offline coverage test](../evidence/qwen4/verification-suffix.json) gave the following best observed results over those settings.

| Input | Answer length | Committed tokens per cycle, including one target prediction |
| --- | ---: | ---: |
| 16K orders | 192 | 1.16 |
| 16K orders | 1,024 | 1.31 |
| 32K code | 1,024 | 1.22 |

At 1.31 tokens per cycle, all work would need to fit in about 14.6 ms to reach 90 tokens/s. Even the single-token path took about 28 ms in the [earlier direct profile](INFERENCE_BOTTLENECKS.md). These prompts provide too little repetition to justify integrating that lookup by default. Highly repetitive edits remain untested. This simulation measures coverage only.

## Single-token generation and other models

All three [row schedules](../evidence/qwen4/verification-decode.json) matched the packed reference across 11 single-token shapes in four alternating rounds. The large Q5_K median was 0.329 ms for the control and 0.331–0.335 ms on the variants. The 65,536-row Q6_K proxy took 1.023 ms on the control and 1.026–1.053 ms otherwise. Q8_0 results varied widely. There was no consistent reason to change the direct schedule.

The combined build passed [14 long](../evidence/qwen4/verification-mix-dense.json) and [36 short](../evidence/qwen4/verification-mix-short-blocks.json) tensor checks in each of two rounds. [Transfer checks](../evidence/qwen4/verification-transfer.json) covered Qwen2.5-1.5B, Qwen3.5-0.8B and SmolLM2-360M at 512 and 2,048 prompt tokens with 64 outputs. The combined build matched stock IDs and text on all 24 requests including warmups. Packed also matched all 24. These are direct regressions and include fallback paths. They do not test multi-token generation on those models.

## Matching direct-generation arithmetic

Keeping the same prompts, weights, replay path and eight-token blocks, the [projection experiment](../evidence/qwen4/verification-arithmetic.json) switched short dense operations to the matrix-vector implementation used by direct generation. Normal short-block dispatch changed positions 674 and 760. The direct path matched every decision on both inputs. The switch covers Q5_K, Q6_K, Q8_0, BF16 and FP32 together. This experiment cannot identify a single responsible type.

The stronger [full-logit check](../evidence/qwen4/verification-logits.json) used the installed packed library for direct generation. It hashed all 248,320 FP32 scores at each of 1,024 positions, including the first prediction. The score digest matched in each case, including the trial that forced a rejection at each of seven positions. This covers 254,279,680 scores per answer. It establishes equality of the retained score streams for these inputs. It does not establish identical internal caches or guarantee correctness for other models or sampling.

| Fresh input | Exact block IDs | Exact after seven rejections | Prompt tokens/s | Target-only tokens/s | Time per cycle |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16K orders | 1,024/1,024 | 1,024/1,024 | 821.74 | 65.86 | 121.36 ms |
| 32K code | 1,024/1,024 | 1,024/1,024 | 791.83 | 65.87 | 121.34 ms |

Each timing is one separate uninstrumented run with perfect guesses. An average cycle retained 1,023 / 128 tokens. At 90 tokens/s the budget is 88.80 ms. That requires about **1.37× faster verification** even when guesses are free. With 15 ms of proposal work it would require about 1.64× at perfect acceptance. Fewer accepted guesses require more. A faster predictor alone cannot deliver the target with this verifier.

The [two- and four-column prototypes](../evidence/qwen4/verification-shared.json) move the loop over input columns inside the reduction over weights. Both changed FP32 outputs on Q5_K and Q6_K shapes. We stopped each on its first failed round and excluded those variants from the server. On the [full-model projection checks](../evidence/qwen4/verification-candidates.json), the narrow Q8 prefill candidate matched the 1,024-token answer but took 17.84 s for the prompt versus 17.72 s for packed. The combined build matched the short answer but changed token 674 on the longer one. Neither replaces the installed backend.

## Real generation with Qwen's native MTP head

The [server experiment](../validation/gguf/build_exact_verify.py) selects direct-style projections on short graphs that return multiple logit vectors. Ordinary prefill ends in a single logit vector even if the last batch is short. This distinction preserved the prompt tail on the fixtures. The [Q8-only screen](../evidence/qwen4/verification-q8-columns.json) kept Q5_K and Q6_K on their original matrix-vector schedule. Both Q8 variants matched the scalar control across all 40 shapes in two rounds. Sharing two columns reduced the large Q8 projection at width four from 0.291 to 0.262 ms. Sharing four took 0.487 ms. We used the two-column variant for real depth-three MTP.

The [actual server runs](../evidence/qwen4/verification-server.json) used greedy decoding and fresh prompts with 1,024 generated tokens each. Tracing confirmed that the verification graph ran. The [earlier direct results](../evidence/qwen4/bottlenecks/long-answers.json) use the same input, model, server and output hashes. They are historical context. Each new row is one traced request, with no alternating pairs or claim of a repeatable speedup. Time excludes loading the model.

| Fixture | Mode | Prompt tokens/s | Generated tokens/s | First token | Complete request |
| --- | --- | ---: | ---: | ---: | ---: |
| 16K orders | Earlier direct | 902.40 | 35.93 | 18.16 s | 46.63 s |
| 16K orders | Direct-style verification | 778.09 | 42.45 | 21.06 s | 45.16 s |
| 16K orders | Same, shared Q8 pairs | 777.53 | **44.02** | 21.08 s | **44.32 s** |
| 32K code | Earlier direct | 867.84 | 34.71 | 37.77 s | **67.32 s** |
| 32K code | Direct-style verification | 759.66 | 34.12 | 43.15 s | 73.13 s |
| 32K code | Same, shared Q8 pairs | 761.15 | **35.63** | 43.06 s | 71.77 s |

All four experimental requests matched every direct output ID and the final text. The paired Q8 variant and scalar control accepted the same number of guesses, 718 of 911 on orders and 652 of 1,110 on code. Its generation rates were 3.7% and 4.4% higher than the scalar verifier in these runs. The complete requests took about 1.9% less time on each. Both 16K variants logged a compute-buffer size warning at shutdown (481.4 MiB allocated, 455.9 MiB expected). Earlier b13044 MTP runs showed it too. Neither 32K run logged this warning. The separate bitwise score comparison above covers the scalar block probe. The live server checks cover IDs and text.

**Decision.** Keep direct mode enabled. Code lost more time before the first token than generation recovered. The two-column change alone fell short of the 3% end-to-end gate, even before repeatability and transfer requirements. At these observed rates, 16K needs about 2.06× the prompt throughput and 2.04× the generation throughput. Code needs 2.10× and 2.53× respectively. The next useful experiment is to reuse Q5_K and Q6_K weights while retaining the single-token reduction order. Reject the first mismatch against the scalar oracle. In parallel, measure the extra prompt work introduced by the native MTP head separately from direct prefill. Never charge cached tokens as fresh work.

## Reducing draft cost while keeping full target scores

The [draft projection](../validation/gguf/build_draft_rows.py) can score a prefix of the vocabulary for **proposals only**. For example, 65,536 rows out of 248,320 avoid about 74% of the output weight rows on each guess. Contiguous rows avoid a gather. One Metal dispatch computes those dot products and writes negative infinity for the other proposal scores. The target still evaluates every score, reads the full prompt and decides every token. This experiment is greedy and specific to the identified b13044 single-token Q6_K draft graph. Vocabulary order can favor certain languages. The result needs testing on more tokenizers and scripts.

Ten [GPU checks](../validation/gguf/draft_rows_probe.cpp) covered the bitwise scores of retained rows, the end of the masked region, and cases where the optimization must stay off. They include missing graph markers, a multi-column target, unrelated tensor names, a small vocabulary and disabled or invalid limits. The [history experiment](../validation/gguf/build_draft_history.py) can also delay the start of the draft prompt for one fresh text request. It preserves absolute positions. This only limits the initial draft history, with no rolling window during generation.

### Screening on fresh requests

The [individual requests](../evidence/qwen4/verification-draft.json) use one isolated build for both direct and speculative runs, including the Q8 pair verifier. Each starts with an empty cache and generates 1,024 tokens. Timings exclude loading and hashing. All rates are tokens per second. Draft time comes from the server counter for proposal generation, already included in wall time. The integer after MTP is the maximum number of guesses. All draft history is retained unless indicated. Each row is **one exploratory measurement**.

| Input | Mode | Draft rows | Prompt | Generation | First token | Wall | Draft time | Accepted / proposed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16K orders | Direct | — | 895.55 | 35.13 | 18.30 s | 47.43 s | — | — |
| 16K orders | MTP 3 | All | 779.83 | 44.06 | 21.02 s | 44.23 s | 4.64 s | 718 / 911 |
| 16K orders | MTP 3 | 16,384 | 776.54 | 45.36 | 21.11 s | 43.66 s | 2.12 s | 697 / 974 |
| 16K orders | MTP 3 | 32,768 | 772.81 | 45.74 | 21.21 s | 43.57 s | 2.29 s | 701 / 962 |
| 16K orders | MTP 3 | 65,536 | 778.24 | 48.63 | 21.06 s | 42.09 s | 2.52 s | 717 / 914 |
| 16K orders | MTP 3, last 2,048 | 65,536 | 823.37 | 45.85 | 19.91 s | 42.22 s | 2.58 s | 705 / 951 |
| 16K orders | MTP 3, last 256 | 65,536 | 829.51 | 46.22 | 19.76 s | 41.89 s | 2.50 s | 701 / 962 |
| 16K orders | MTP 1 | 65,536 | 770.66 | 46.25 | 21.26 s | 43.38 s | 1.80 s | 492 / 530 |
| 16K orders | MTP 2 | 65,536 | 758.72 | 46.14 | 21.60 s | 43.77 s | 2.29 s | 644 / 756 |
| 16K orders | MTP 5 | 65,536 | 776.61 | 40.07 | 21.10 s | 46.63 s | 3.30 s | 779 / 1,211 |
| 32K code | Direct | — | 862.60 | 34.18 | 37.99 s | 67.93 s | — | — |
| 32K code | MTP 3 | All | 766.49 | 35.35 | 42.77 s | 71.70 s | 5.86 s | 652 / 1,110 |
| 32K code | MTP 3 | 65,536 | 764.28 | 38.07 | 42.89 s | 69.76 s | 3.31 s | 650 / 1,116 |
| 32K code | MTP 3, last 256 | 65,536 | 792.58 | 32.35 | 41.35 s | 72.98 s | 3.61 s | 572 / 1,350 |
| 32K code | MTP 1 | 65,536 | 750.86 | 41.92 | 43.62 s | 68.01 s | 2.07 s | 447 / 576 |
| 32K code | MTP 2 | 65,536 | 761.61 | 39.00 | 43.04 s | 69.27 s | 2.94 s | 581 / 883 |
| 32K code | MTP 5 | 65,536 | 761.07 | 29.68 | 43.07 s | 77.53 s | 4.69 s | 693 / 1,641 |

All 17 requests matched their packed direct reference on output IDs and text, including all four depths on both prompts. The traces confirmed the number of guesses scored across the target graphs. A separate run interrupted by a render restart was discarded. These results are from after the render and encoders finished.

**The shortlist saves proposal work.** At depth three, 65,536 rows cut proposal time by 2.12 s on orders and 2.55 s on code. Complete requests improved by 2.14 s and 1.95 s relative to full-vocabulary drafting. Going smaller reduced acceptance on orders. Limiting initial draft history to 256 tokens shaved 1.30 s off the first token on orders, but the 0.20 s difference in total time is too small to select it. It cost 3.22 s overall on code. For repeated testing we selected three guesses and full history for its orders decode rate and lower risk of losing prompt context.

**Where the time goes.** For 1,023 tokens after the first, depth three with 65,536 rows took 21.04 s on orders and 26.87 s on code. Subtracting the measured proposal time leaves 18.52 s and 23.56 s for verification, catch-up, state, sampling and synchronization together. If proposals were free at the same acceptance rates, that would yield **55.25 and 43.42 tokens/s**. Holding proposal cost fixed, reaching 90 would require speeding up the remaining work by **2.09× and 2.93×** respectively. These are estimates based on single requests. A different proposal distribution changes the calculation.

**Q5 and Q6 scheduling.** The [locality experiment](../evidence/qwen4/verification-k-locality.json) changed the order of workgroups or evaluated two adjacent columns in one group while keeping the same dot products. The four variants matched all 26 shapes in both rounds, 3,496,080 FP32 values per screen. The two-column variant took 0.578 vs 0.587 ms for the large Q5_K case at width four and 0.955 vs 0.977 ms at width eight. The 248,320-row Q6_K proxy at width four took 7.128 vs 7.131 ms. It uses repeated weight rows. No scheduling change was promoted.

The [other-model controls](../evidence/qwen4/verification-draft-transfer.json) cover 24 direct requests including warmups across Qwen2.5-1.5B, Qwen3.5-0.8B and SmolLM2-360M. The candidate server matched the stock output IDs and text with draft environment variables set and MTP disabled. These checks cover direct fallback only.

### Five alternating pairs on 16K orders

The [ten additional requests](../evidence/qwen4/verification-draft-pairs.json) followed the exploratory runs. We alternated which mode ran first in each pair and started a fresh server for every request. Both modes used the same experimental libraries. Each request generated 1,024 tokens and matched the installed packed direct reference on every ID and the text digest. The orders task was also used for tuning, so this measures repeatability on that input.

| Mode | Prompt tokens/s | Generated tokens/s | First token | Wall | Wall range | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 891.84 | 34.64 | 18.38 s | 47.91 s | 47.61–48.75 s | 19.89 GiB |
| Three guesses, 65,536 rows, full history | 769.67 | 47.14 | 21.29 s | 43.01 s | 42.76–43.88 s | 19.88 GiB |

Values are medians except for the wall ranges. RSS covers the child process including loading and mapped pages. **Median paired wall savings were 10.10%**, with individual savings of 9.97–10.75%. Median generation throughput rose 36.1%. The first token took 2.92 s longer. If those rates held at other output lengths, the time saved after the first token would cover the extra setup near 382 output tokens. This estimate should not be used as a routing rule without other prompts.

Every draft request accepted the same 717 of 914 guesses. The five draft servers each warned on shutdown that a Metal compute buffer used 481.41 MiB versus 455.90 MiB reserved. The direct servers did not. The warning comes from the b13044 context destructor comparing the scheduler's final buffer size with its reservation. The cause of the growth is unresolved. No timing excludes a request because it logged this warning.

The measured draft path still needs about 2.08× the prompt throughput and 1.91× the generation throughput to reach 1,600 and 90 tokens/s. Across the five repeats the median estimated rate with free proposals was 53.44 tokens/s. At current proposal cost the remaining generation work needs a 2.17× speedup. Profile the multi-output verification graphs and draft catch-up separately before attempting a more complex predictor.

### A multilingual check

The [held-out test](../evidence/qwen4/verification-draft-tickets.json) used 4,096 input tokens of fictional Thai, Japanese and Chinese support tickets with a Thai instruction. The [fixture generator](../validation/gguf/verification_fixture.py) creates it locally. All four completions matched the packed direct reference on all 192 IDs and the text. These are single requests. The test measures equivalence to greedy generation, without rating the model's language skills.

| Mode | Prompt tokens/s | Generated tokens/s | First token | Wall | Accepted / proposed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 920.58 | 36.54 | 4.45 s | **9.68 s** | — |
| Three guesses, 65,536 rows | 813.99 | 28.69 | 5.03 s | 11.69 s | 93 / 292 |
| Three guesses, 131,072 rows | 791.29 | 31.65 | 5.18 s | 11.22 s | 105 / 256 |
| Three guesses, all rows | 796.46 | 40.03 | 5.15 s | 9.92 s | 127 / 192 |

The 65,536-row prefix excluded 51 of 192 output tokens here, compared with 7 of 1,024 on orders and 14 of 1,024 on code. Even the larger prefix excluded 33. The full draft recovered acceptance, but setup erased its generation advantage. All three speculative runs logged a buffer size warning on shutdown.

**Decision.** Keep the [experiments](../validation/gguf/README.md#draft-vocabulary-and-recent-prompt-history) isolated. Direct generation won on this shorter request and effectively tied the best code variant. Test a draft vocabulary selected from prompt IDs and recently committed tokens, including its gather cost. Choose direct mode if setup cannot be amortized. Evaluate that policy on separate workloads with no access to future IDs. The buffer growth, first-token penalty and performance on other architectures are unresolved.

## Where the verifier spends time

A [sampled trace](../evidence/qwen4/verification-phases.json) covers three parts of the 16K orders request with three guesses, 65,536 draft rows, full history and the Q8 pair verifier. The 1,024 generated IDs and text matched direct generation. We sampled four graphs per phase, checked the attention query length and verified that the command ranges covered each graph exactly once. The draft projection has four streams per token. A projection width of 8,192 therefore represents 2,048 tokens in these draft prompt graphs.

| Phase | Mean sampled GPU time | Largest intervals |
| --- | ---: | --- |
| Main prompt, 2,048 tokens | 2,473.35 ms | Experts 482.42 ms, attention 446.05 ms, large Q5 projection 261.52 ms |
| Draft prompt, 2,048 tokens | 133.51 ms | Attention 44.66 ms, Q5 input projection 24.42 ms, experts 19.75 ms |
| Verification, four tokens | 62.28 ms | Experts 16.46 ms, large Q5 projection 11.20 ms, Q6 stream projection and neighbors 7.03 ms, Q6 output projection 6.97 ms |

Times are sums of GPU command-buffer durations. Splitting the buffers perturbs scheduling. Each interval is attributed to its first encoded operator, so fused neighbors can contribute to a projection's time. The verification samples include all four scores, regardless of which guesses were accepted. They omit CPU handling, draft generation and state restoration outside that graph. The trace did not capture individual draft steps. Use the server's proposal counter for that cost.

### Tiled transpose for prompt processing

One FP32 layout conversion accounted for 154.61 ms per sampled main prompt graph. Recurrent replay stores convolution history by channel for rollback. It transposes the combined history and input before the convolution. Direct generation usually takes an already fused path here.

The [new kernel](../metalport/gguf/tile_copy.metal) moves 32-bit words through a padded threadgroup tile. It handles incomplete tiles and padded or batched input. The [dispatcher](../metalport/gguf/build_tiled.py) selects it only for same-shape FP32 materialization of a transpose with compatible strides and at least 64 entries per inner axis. Other layouts use the existing copy. No change to the checkpoint, quantization, computation order or cache policy is required.

Both tile sizes matched the original library and a CPU index calculation on [nine shapes in four alternating rounds](../evidence/qwen4/verification-tile-copy.json). The 8,192 × 2,051 case took 5.35 ms originally, 1.47 ms with a 16 × 16 tile and 1.59 ms with a 32 × 32 tile. We selected 16 for this workload. The 32 tile did better on the square matrix. Each round used 16 warmups and 65 measured dispatches per shape.

These [fresh comparisons](../evidence/qwen4/verification-copy-server.json) changed only the Metal library inside the isolated experimental server. Each request matched all 1,024 IDs and the text. Each mode has **one trial**, without the five pairs used for the earlier draft comparison.

| Workload | Tile dispatches | Prompt tokens/s, original → tiled | Generation tokens/s, original → tiled | Wall seconds, original → tiled |
| --- | ---: | ---: | ---: | ---: |
| 16K orders, three guesses | 256 | 772.10 → 812.44 | 48.25 → 48.00 | 42.43 → 41.48 |
| 16K orders, direct | 8 | 895.45 → 891.97 | 35.32 → 35.36 | 47.27 → 47.30 |
| 32K code, direct | 16 | 830.04 → 851.05 | 30.70 → 32.90 | 72.82 → 69.61 |

The speculative request gained 5.2% in prompt throughput. Both modes of that comparison accepted 717 of 914 proposals and still issued the shutdown buffer warning. The direct runs used few eligible copies. The 32K generation rate also changed despite no eligible copy on the single-token path. Treat that pair as inconclusive. Keep packed direct generation as the default.

The [packaged CLI check](../evidence/qwen4/verification-copy-cli.json) used the standard b13044 runtime and a clean backend build. The new opt-in `tiled` variant ran 16K orders at 892.40 prompt tokens/s, compared with 890.86 for packed. The 1,024-token responses matched. The [transfer tests](../evidence/qwen4/verification-copy-transfer.json) matched all IDs and text on 24 stock comparisons across Qwen2.5-1.5B, Qwen3.5-0.8B and SmolLM2-360M. This covers fallback behavior, without establishing a speedup or guaranteeing use of the tiled operation on all models.

### Vector accumulators for the full Q6 vocabulary

The previous attempt at sharing quantized weights across columns changed some FP32 scores. The [new generator](../validation/gguf/build_verify_columns.py) puts one token in each component of a vector accumulator. It keeps the K loop, quantized coefficients and reduction within each token. A single weight load can contribute to several tokens. The [screen](../evidence/qwen4/verification-vector-columns.json) compared five alternatives against the Q8-pair verifier on 26 shapes in two alternating rounds. Every output digest matched the control, including the smaller and fallback shapes.

| Schedule | Q6 vocabulary, 4 tokens | Q6 vocabulary, 8 tokens | Large Q5, 4 tokens |
| --- | ---: | ---: | ---: |
| Q8 pair control | 7.15 ms | 14.11 ms | 0.574 ms |
| Two-component vectors | 5.31 ms | 10.45 ms | 0.576 ms |
| Four-component vectors | **4.47 ms** | **8.57 ms** | 2.238 ms |

These are synthetic kernel medians, including dispatch. The vocabulary proxy repeats quantized rows to limit setup time. The four-component version slowed Q5 substantially. The [selected verifier](../validation/gguf/build_verify_selected.py) enables it only on a large, compatible Q6_K output with four or eight columns. Q5 stays on its original path. The draft still uses a separate, single-column graph. All target IDs remain eligible.

**Full-score audit.** On both long inputs, the selected library matched the packed direct reference bit for bit across all 248,320 FP32 scores at each of 1,024 retained predictions. We forced three rejections at [width four](../evidence/qwen4/verification-q6-scores-four.json) and seven at [width eight](../evidence/qwen4/verification-q6-scores.json) per prompt. The four passes covered 1,017,118,720 score comparisons, with the same two continuations checked at both widths. This covers greedy scoring and recovery on these fixtures. Live MTP checks below compare the IDs and text. Neither check proves cache equality on arbitrary prompts or equivalence for sampling.

The [server experiment](../evidence/qwen4/verification-q6-server.json) holds the tiled copy, Q8 pairs, draft depth of three, full draft history and 65,536 proposal rows fixed. Only the Q6 projection changes. The trace confirmed 304, 371 and 97 vector dispatches respectively, each covering the full target vocabulary. Both builds matched the packed direct output on every ID and the text. Each pair had identical proposal counts, accepted guesses, verification widths and transpose counts.

| Input / output tokens | Prompt tokens/s, tiled → tiled + Q6 | Generated tokens/s, tiled → tiled + Q6 | Wall seconds, tiled → tiled + Q6 |
| --- | ---: | ---: | ---: |
| Orders 16,384 / 1,024 | 812.44 → 809.20 | 48.00 → 48.54 | 41.48 → 41.33 |
| Code 32,768 / 1,024 | 799.74 → 797.45 | 38.30 → 40.09 | 67.69 → 66.61 |
| Multilingual 4,096 / 192 | 777.53 → 845.12 | 27.56 → 29.75 | 12.20 → 11.27 |

These are single exploratory pairs. The orders control was collected earlier in this session. The new kernel is off during prefill, so the multilingual prompt speed difference shows the variability of these measurements. The first two trials produced less than 3% end-to-end savings from the vector projection alone. The earlier direct multilingual request took 9.68 seconds. Both speculative builds retained the shutdown buffer warning on orders and the multilingual request.

**Remaining gap.** The combined orders run would need 1.98× the prompt rate and 1.85× the generation rate for 1,600 and 90 tokens/s. Code needs 2.01× and 2.24× respectively. At unchanged acceptance, subtracting the measured proposal time would give only 55.84 tokens/s on orders and 46.01 on code. The largest remaining opportunities include reusing routed expert weights across tokens and improving Q5 projections without changing their reduction order. Keep the new verifier experimental. [Reproduction steps](../validation/gguf/README.md#check-the-selected-q6-output-projection) include full-score and dispatch checks.

### Expert reuse and short Q4 projections

How often can four tokens share weights? We [sampled the selected experts](../validation/gguf/build_route_trace.py) on the first four-token verification graph and every fifth such graph thereafter. Each of 40 layers selected eight experts per token. A GPU copy saved the 32 indices while they were still live. This alters the command stream, so the trace supplies counts only. The [aggregated evidence](../evidence/qwen4/verification-route-profile.json) excludes raw route IDs and timings. Each request matched the direct token IDs and text.

| Prompt | Four-token graphs sampled | Mean distinct experts out of 32 | Repeated selections | Selections potentially saved by pairing |
| --- | ---: | ---: | ---: | ---: |
| Orders 16K | 61 / 304 | 21.32 | 33.4% | 25.1% |
| Code 32K | 75 / 371 | 20.02 | 37.4% | 27.4% |
| Multilingual 4K | 20 / 97 | 21.23 | 33.7% | 25.1% |

For an expert chosen three times, two calls could share a weight read and the third would run separately. This saves one read, while perfect reuse across all three could save two. The fractions count opportunities before hardware caching, index handling and the cost of two independent activation streams. They cannot predict a throughput gain on their own.

The [kernel screen](../evidence/qwen4/verification-route-kernels.json) tested 25 synthetic shapes and routing patterns in two opposite orders. Dispatching narrow strips of output rows across all 32 selections barely changed the Q4 mixed case. IQ4 gate timing varied substantially even between control runs. The fixed-depth Q5 loop gave no reliable improvement. **Fully unrolling it changed FP32 outputs at widths 2, 3, 4, 6 and 8.** We excluded that build from model tests.

The [selected Q4_K change](../validation/gguf/build_verify_routes.py) uses lanes 16–31 for extra rows when K is 512. These lanes normally have no weight block to process. A shuffle returns the second set of contributions to the same lane positions as the original before each reduction. This keeps all experts and the original summation order. The path requires row divisibility and two to eight input tokens. The four-token mixed case, with 21 distinct experts, went from **0.393 to 0.308 ms** including dispatch. All 25 digests matched, including fallback paths. The [Q4 score audit](../evidence/qwen4/verification-route-scores.json) matched each direct score on both long prompts.

### Convolution without a prompt transpose

The [experimental fusion](../validation/gguf/build_replay_conv.py) reads the three history columns and new prompt directly in channel-first storage. Each thread evaluates up to eight successive four-tap windows and applies SiLU. The graph still stores the original history for rollback. Fusion requires a single sequence, compatible FP32 strides, safe buffer ranges and no other use of the intermediate outputs. Short inputs, other filter lengths and separately requested intermediate values retain the existing operations.

In [four alternating rounds](../evidence/qwen4/verification-replay-conv.json) the 8,192-channel, 2,048-token case took **1.30 ms** versus **2.78 ms** with the tiled transpose. All ten output tensors, ten history copies and one retained intermediate matched by digest. We checked the actual dispatch counts on four eligible shapes and six fallback cases. Each round used 16 warmups and 65 measurements per shape. The timings include saving history.

The [combined audit](../evidence/qwen4/verification-replay-scores.json) used the new convolution and Q4 path together. Both long prompts matched the direct reference across all 248,320 FP32 vocabulary scores at 1,024 retained positions each, including three forced rejection positions per prompt. These 508,559,360 score checks repeat the two Q4 audit prompts. They do not establish equivalence on arbitrary prompts or sampling.

### Live requests with both changes

The [paired results](../evidence/qwen4/verification-replay-server.json) compare the tiled Q6 verifier with the same build settings plus the two changes above. We used the M5, the same UD-IQ4_XS files, full history, depth three and 65,536 draft rows. Loading is excluded. The orders candidate ran first followed immediately by a fresh control. Code and multilingual use the earlier Q6 controls. There is only one comparison per workload. This is a screen for regressions and promising changes. The effects of each kernel on full requests have yet to be isolated.

| Input / output tokens | Copies replaced | Prompt tokens/s, previous → combined | Generated tokens/s, previous → combined | Wall seconds, previous → combined |
| --- | ---: | ---: | ---: | ---: |
| Orders 16,384 / 1,024 | 240 | 804.65 → 832.16 | 49.74 → 52.43 | 40.94 → 39.20 |
| Code 32,768 / 1,024 | 480 | 797.45 → 808.35 | 40.09 → 41.34 | 66.61 → 65.29 |
| Multilingual 4,096 / 192 | 60 | 845.12 → 855.93 | 29.75 → 31.41 | 11.27 → 10.87 |

All 2,240 generated IDs and all three text responses matched the direct references. Both sides had identical verification widths, full Q6 coverage and accepted proposal counts. For orders, the 1.73 seconds saved split into 0.67 seconds of prompt processing and 1.06 seconds of generation. The three wall-time reductions were 4.23%, 1.98% and 3.56%. The earlier 9.68-second direct multilingual result still beats this speculative run.

**Buffer warning.** Both builds reported the same expected and actual Metal sizes at shutdown on orders (455.90 and 481.41 MiB) and multilingual (451.70 and 469.33 MiB). Code reported no mismatch. The expected sizes match the smaller graph reservations in the server logs. Instrument the draft context separately to identify the allocation that grows before changing buffer sizing.

**Decision.** Keep both changes experimental and packed direct generation as the default. Orders would still require 1.92× the prompt throughput and 1.72× the generation throughput to meet the goals. Even eliminating the measured 2.54 seconds of proposal time outright would yield about 60 generated tokens/s at the same acceptance rate. Next, test explicit pairing of repeated experts in the IQ4 projections, measure the scheduling cost and repeat the full comparison on independent prompts. [Reproduction steps](../validation/gguf/README.md#check-short-expert-dispatches-and-the-replay-convolution).

### Sharing IQ4 expert weights during verification

The [route sample](#expert-reuse-and-short-q4-projections) suggested pairing tokens that use the same expert. We first tried decoding the packed weights once into registers and applying them to two activation vectors. That implementation changed FP32 digests, including a case without shared experts. Moving the branch outside the arithmetic loop fixed the no-overlap case but left mismatches on actual pairs. We rejected those prototypes before model evaluation.

The [new placement](../validation/gguf/build_expert_banks.py) keeps the existing dot product intact. Each lane reads one of the 32 expert IDs. A bit mask identifies the first and second occurrences of each expert, then the third and fourth, and so on. For each pair, two SIMD groups read the same weight rows for different tokens. Each original slot covers half the rows for both tokens, preserving the destination slots. Unmatched tokens use both groups for their own rows. Negative skip IDs retain the zero path. This lets the cache serve neighboring reads. We did not measure physical DRAM traffic.

The dispatcher requires four tokens with eight selected experts each, one shared activation per token, contiguous IQ4_XS weights and FP32 activations, and whole row tiles. The selected schedule requires a multiple of 16 output rows and K from 256 to 2,048 in whole 256-element blocks. Single-token decoding, the expanded down projection, and large prompt graphs keep their existing paths.

The [first screen](../evidence/qwen4/verification-expert-banks.json) compared pairing, placement and row widths. Explicitly copying weights to threadgroup memory took 1.125 ms on mixed routing versus 1.017 ms for the previous path. The [second screen](../evidence/qwen4/verification-expert-widths.json) separated pairing from output width. The following times cover a graph of **eight independent IQ4 projections** with disjoint weight banks. Each projection has 2,048 inputs, 512 outputs and four tokens. Each round warms up eight times and measures 41 graph executions. Values are medians of two rounds run in opposite orders.

| Synthetic routing | Previous, 2 rows | 8 rows alone | 8 rows with pairing |
| --- | ---: | ---: | ---: |
| 21 distinct experts, including two triples | 1.021 ms | 0.990 ms | **0.945 ms** |
| Same counts with fractional input scaling | 1.023 ms | 0.993 ms | **0.951 ms** |
| 16 experts, each used twice | 1.059 ms | 1.008 ms | **0.832 ms** |
| 8 experts, each used four times | 1.007 ms | 0.856 ms | **0.811 ms** |
| All 32 distinct | 1.398 ms | **1.360 ms** | 1.365 ms |

All schedules in these two screens matched all 15 tensor digests, including missing slots, padded route storage and smaller fallback shapes. In the mixed case, the paired schedule took 7.5% less time than the previous kernel and 4.6% less than the equal-width control. With no overlap, pairing offered no advantage at equal width.

### Sharing weights across longer prompt groups

The existing gate and up projection shares unpacked weights across up to 64 routed tokens. The [prompt experiment](../validation/gguf/build_prompt_reuse.py) combines the first two adjacent groups of each expert when both fit the chosen capacity. It writes results in two passes to keep the existing 16 KiB scratch allocation. All 16 output checks passed across [two alternating rounds](../evidence/qwen4/verification-prompt-reuse.json).

| Maximum combined tokens | Uniform routing | Skewed routing |
| --- | ---: | ---: |
| 64, previous | 7.734 ms | **8.282 ms** |
| 80 | **7.571 ms** | 8.429 ms |
| 96 | 7.611 ms | 8.750 ms |
| 128 | 8.542 ms | 9.801 ms |

A capacity of 80 helped uniform routing by 2.1% and cost 1.8% on skewed routing. The larger accumulator sets also affect groups with no usable partner. These are isolated timings. We retained the 64-token implementation in both live builds.

### Live test of paired expert placement

The [matched server and score report](../evidence/qwen4/verification-expert-server.json) uses the same M5, weights, runtime, replay convolution, Q6 verifier, full draft history, depth three and 65,536 draft rows. Both long prompts loaded the paired IQ4 pipeline and matched direct generation on every FP32 score across 1,024 retained predictions and 248,320 vocabulary entries per prompt. The serialized state digests at positions 0, 1, 3, 6 and 1,023 matched the [previous verifier](../evidence/qwen4/verification-replay-scores.json) on each input. These checks include three forced rejections. They cover the tested greedy continuations and checkpoints only.

One fresh pair per workload, with the control first on orders and multilingual and the candidate first on code. The comparison checks library hashes against the kernel screen, identical prompt dispatch counts, equal draft acceptance and complete target coverage. Loading is excluded. Only the short IQ4 gate and up projections differ between the builds. The prompt path is unchanged, so prompt rate differences show run variation.

| Input / output tokens | Prompt tokens/s, previous → paired | Generated tokens/s, previous → paired | Wall seconds, previous → paired |
| --- | ---: | ---: | ---: |
| Orders 16,384 / 1,024 | 828.57 → 811.69 | 50.05 → 51.32 | 40.22 → 40.12 |
| Code 32,768 / 1,024 | 770.27 → 733.01 | 39.20 → 39.76 | 68.65 → 70.45 |
| Multilingual 4,096 / 192 | 803.51 → 830.75 | 28.77 → 29.94 | 11.74 → 11.31 |

The three paired runs matched all 2,240 direct IDs and the text. Both builds accepted 717 of 914 guesses on orders, 650 of 1,116 on code and 93 of 292 on multilingual. Only the two long inputs have the full-score and state checks. Both builds retained the shutdown buffer warning on orders and multilingual.

Generation took 0.50, 0.36 and 0.26 seconds less respectively. The unchanged prompt phase varied by more than two seconds on code. Wall time fell by 0.24% on orders, rose by 2.64% on code and fell by 3.65% on multilingual. The previous direct multilingual run was faster at 9.68 s. These single pairs do not establish a reliable end-to-end speedup. Keep the paired kernel experimental.

**Distance to the targets.** On orders, the measured 20.19 s prompt phase would need to fall to 10.24 s for 1,600 tokens/s. Generating the remaining 1,023 tokens would need to fall from 19.94 s to 11.37 s for 90 tokens/s. Pairing affects only a fraction of verification and cannot close the prompt gap. Measure the gate, up, SwiGLU and down operations together before attempting a larger fusion. [Reproduction instructions](../validation/gguf/README.md#measure-iq4-expert-weight-reuse).

## Fusing short SwiGLU and scheduling prompt attention

### Four-token expert verification

The [new four-token path](../validation/gguf/build_gate_rows.py) reads the input for both projections, accumulates the gate and up values independently in FP32 and writes only the SwiGLU result. It keeps the routed expert and token pairing. The change removes two intermediate tensors from the computation, but the graph allocator can still reserve space for them. The [eligibility check](../validation/gguf/build_short_swiglu.py) requires matching contiguous IQ4_XS weights, aligned strides, shared FP32 inputs, eight routes per token, depth 512–2,048 in whole 256-element blocks and complete output tiles. A visible intermediate, other consumer, incompatible layout or different activation keeps the normal path.

Each [probe](../validation/gguf/expert_reuse_probe.cpp) uses eight independent pairs of projection banks for the main shapes. Across two alternating rounds of eight warmups and 41 timed iterations, the 12 alternatives matched the control on 17 output digests each, including skipped experts, odd sizes, a visible intermediate and GEGLU. The probe counts fused calls as well as checking outputs. Times below are medians in milliseconds for the whole synthetic graph.

| Schedule | Mixed routes | All shared | Fractional inputs |
| --- | ---: | ---: | ---: |
| Paired eight-row control | 1.742 | 1.456 | 1.782 |
| Serial, two rows | 1.663 | 1.592 | 1.679 |
| Interleaved, two rows | 1.684 | 1.416 | 1.676 |

[Separate SIMD groups](../evidence/qwen4/verification-short-swiglu.json) required a barrier to exchange the results. Even their fastest mixed case took 1.725 ms against a 1.724 ms control in that sweep. [Keeping both values private](../evidence/qwen4/verification-private-glu.json) avoided that exchange. Interleaving two rows improved all eight main medians, with a 3.3% reduction on mixed routes. Serial execution was faster on mixed routes but slower on shared routes.

### Prompt query locality

[Splitting eight attention heads](../evidence/qwen4/verification-prompt-heads.json) into two groups of four cost extra reads. At 512 queries and 32,768 keys it took 21.83 ms against 13.91 ms. [Changing query order](../evidence/qwen4/verification-attention-index.json) gave a better result. The selected grid schedules 32 consecutive queries for a head group instead of eight. The same keys, masks, reduction order and output positions are used. All variants matched all 24 output digests, covering 30,737,920 FP32 values per pass.

[Four alternating rounds](../evidence/qwen4/verification-attention-sustained.json) used four warmups and 15 timed iterations per case per round. Each entry is the median of the four round medians.

| Queries × cache positions | Original grid | 32-query grid | Less time |
| --- | ---: | ---: | ---: |
| 1,024 × 16,384 | 23.172 ms | 22.691 ms | 2.1% |
| 2,048 × 12,288 | 43.239 ms | 41.114 ms | 4.9% |
| 257 × 2,048, two streams | 9.541 ms | 9.494 ms | 0.5% |
| 512 × 32,768 | 13.853 ms | 12.228 ms | 11.7% |

The two largest relative improvements held in all four rounds. These are sparse attention timings. A fresh prompt also runs projections, routing, recurrent layers and other work.

### Attention at the observed batch sizes

The largest isolated gain above used 512 queries. The actual requests mostly used 2,048. A [second four-round test](../evidence/qwen4/verification-joint-causal.json) used the combined server libraries and the observed query sizes, 16 query heads, two KV heads and capacity for 2,051 keys. The synthetic causal mask keeps the latest 128 available keys and samples older keys without replacement. Actual model-selected keys may have different locality. All five FP32 output digests matched.

| Queries × cache positions | Original grid | 32-query grid |
| --- | ---: | ---: |
| 2,048 × 2,048 | 21.331 ms | 21.348 ms |
| 2,048 × 8,192 | 45.726 ms | 45.432 ms |
| 2,048 × 16,384 | 50.867 ms | 50.967 ms |
| 2,044 × 30,720 | 59.855 ms | 59.996 ms |
| 2,048 × 32,768 | 62.192 ms | 61.825 ms |

Every median changed by less than 0.7%. At 32K the candidate won two rounds and lost two. The 11.7% reduction for the smaller batch does not predict the effect on these prompts. A better next attention experiment would measure actual mask overlap before reusing key and value tiles across queries.

### Combined Qwen4 server comparison

The [combined build](../validation/gguf/build_glu_attention.py) adds both selected changes to the paired eight-row verifier. It retains the same quantized weights, full target vocabulary, draft history, 65,536 draft rows, depth three and replay convolution. The [report](../evidence/qwen4/verification-glu-server.json) links the Metal library hashes to [17 SwiGLU cases](../evidence/qwen4/verification-joint-glu.json) and [24 attention cases](../evidence/qwen4/verification-joint-attention.json). We measured one fresh pair per workload on the 10-core M5, alternating the order across workloads. Loading is excluded. No prompt tokens came from a reused prefix.

| Input / output tokens | Prompt tokens/s, paired → combined | Generated tokens/s, paired → combined | Wall seconds, paired → combined |
| --- | ---: | ---: | ---: |
| Orders 16,384 / 1,024 | 812.92 → 803.20 | 52.48 → 50.96 | 39.65 → 40.48 |
| Code 32,768 / 1,024 | 782.23 → 785.91 | 42.15 → 42.15 | 66.17 → 65.97 |
| Multilingual 4,096 / 192 | 858.12 → 861.69 | 31.42 → 31.17 | 10.86 → 10.88 |

The combined libraries reduced the isolated mixed-route median from 1.734 to 1.668 ms. Both sides reproduced the direct output text and all 2,240 generated token IDs. Accepted drafts were unchanged at 717/914, 650/1,116 and 93/292. On each long prompt, the combined verifier also matched every direct FP32 vocabulary score for 1,024 retained predictions and all five reference state hashes after three forced rejections. That covers 508,559,360 scores and ten checkpoints in total. The multilingual check covered IDs and text only. Both builds logged the existing buffer-size warning on shutdown for orders and multilingual.

The two sides ran the same 88, 176 and 22 grouped prompt attention calls on the respective inputs, including draft replay. The candidate logged 12,200, 14,880 and 3,920 fused gate calls. The trace adds a line per fusion to the candidate. Its cost is included in the timings. Code saved 0.20 s, orders took 0.83 s longer and multilingual took 0.03 s longer. With one pair per input, neither change has established a reliable end-to-end advantage. Both remain experimental.

Orders would need to reduce prompt time from 20.40 s to 10.24 s and generation time from 20.07 s to 11.37 s to reach 1,600 prompt and 90 generated tokens/s. A [previous direct profile](INFERENCE_BOTTLENECKS.md#where-the-gpu-spends-time) attributed about 21% of orders prompt time to attention and indexing. Even a 12% reduction across that entire group would save about 2.5% of prompt time at those proportions. The next comparison should separate the changes, equalize logging cost and include the routed down projection. [Reproduction instructions](../validation/gguf/README.md#measure-fused-swiglu-and-prompt-attention).

## Routed expert blocks and dense prompt projections

The previous SwiGLU and attention experiment produced little change in request time. This experiment keeps the original attention grid on both sides. It tests the expert feed-forward block through its final weighted sum and a different shared-memory layout for Q5 prompt weights. The library changes are isolated from the packaged backend.

### Measuring the complete routed path

The [probe](../validation/gguf/expert_reuse_probe.cpp) supplies fixed route IDs and weights. It measures two IQ4_XS projections, SwiGLU, the Q4_K down projection, multiplication by the route weights and summation across experts. It excludes router selection. Six independent weight banks amortize the submission cost on the main shapes. A separate down-only graph measures the same projection dimensions with synthetic activations. Its time includes its own submission overhead.

The [first sweep](../evidence/qwen4/verification-expert-block.json) used a graph with interleaved views and additions. The [ordered sweep](../evidence/qwen4/verification-ordered-block.json) built every view before the additions, as llama.cpp does, and required its fused eight-expert reduction. Each schedule passed all 12 output checks, including skipped experts, different dimensions and shorter batches. The ordered sweep compared 1,443,840 FP32 values per pass in four alternating rounds. Each round recorded the median of 41 runs after eight warmups, excluding the instrumentation pass.

| Ordered graph | Mixed routes | All distinct | All shared | Mixed down alone |
| --- | ---: | ---: | ---: | ---: |
| Published paired verifier | 1.993 ms | 2.790 ms | 1.793 ms | 0.856 ms |
| Fused SwiGLU only | 1.951 ms | 2.737 ms | 1.757 ms | 0.851 ms |
| Fused plus paired four-row down | **1.901 ms** | 2.757 ms | 1.699 ms | 0.824 ms |
| Fused plus unpaired eight-row down | 1.942 ms | 2.792 ms | **1.652 ms** | 0.848 ms |

Mixed routing selects 21 different experts across 32 slots. The [paired four-row version](../validation/gguf/build_down_rows.py) won that case in all four rounds, reducing the median by 4.6% relative to the published verifier. It gives two independent SIMD groups neighboring tokens that chose the same expert. Each half of a SIMD group computes four rows, keeping the original reduction order. The dispatcher requires four tokens, eight selections per token, 512-element Q4_K rows, contiguous FP32 inputs and complete output tiles. Missing routes write zero. Other shapes retain their existing dispatch.

### Dense Q5 prompt layout

The [first dense sweep](../evidence/qwen4/verification-dense-reuse.json) tested reusing the unpacked weights for two output tiles, fixing the tensor operation depth, padding the rows, changing lane placement and vectorizing unpacking. Sharing weights across two accumulators increased the median for the largest Q5 projection from 8.146 to 13.808 ms. Padding the rows to 80 values reduced it to 7.941 ms.

In a [separate sweep of six row spacings](../evidence/qwen4/verification-dense-pitch.json), 72 values per row gave the lowest median on the largest projection, 7.978 ms against 8.125 ms. The [layout](../validation/gguf/build_dense_pitch.py) retains the 64 active elements and adds eight unused half values between adjacent rows. This increases scratch space from 8 to 9 KiB per threadgroup, with no change to model storage, element precision or reduction order. Both two-round sweeps matched all 14 complete tensor digests, including partial tiles and Q8 controls.

The [sustained test](../evidence/qwen4/verification-q5-prompt.json) used the two server libraries with 16 warmups and 65 timed runs per shape in each of four alternating rounds. For 2,048 inputs and 12,288 outputs, the full 2,048-token projection fell from 8.138 to 7.980 ms in the median, winning all four rounds. At 2,044 tokens the median fell from 8.141 to 8.020 ms, winning three rounds. Multiplying those isolated differences by the 210 full calls and 30 partial calls on orders gives **about 37 ms** of potential savings in those target projections. This estimate excludes draft projections, scheduling and other operations.

### Matched server results for the expert block and Q5 layout

The [candidate](../validation/gguf/build_block_selected.py) combines the interleaved gate and up projections with SwiGLU, the paired Q4 down projection and 72-value Q5 weight spacing. Both sides use the same eight-query attention grid, MTP depth three, full draft history, 65,536 draft rows and complete target vocabulary. The [server report](../evidence/qwen4/verification-block-server.json) checks the two library hashes against the [expert](../evidence/qwen4/verification-selected-block.json) and [dense](../evidence/qwen4/verification-selected-dense.json) probes. One fresh pair per input, control first for orders and multilingual, candidate first for code. Wall time excludes loading.

| Prompt / generated tokens | Prompt tokens/s, control → candidate | Generated tokens/s, control → candidate | Wall seconds, control → candidate |
| --- | ---: | ---: | ---: |
| Orders 16,384 / 1,024 | 823.93 → 819.90 | 53.05 → 53.45 | 39.17 → 39.13 |
| Code 32,768 / 1,024 | 814.08 → 801.48 | 41.80 → 42.58 | 64.74 → 64.92 |
| Multilingual 4,096 / 192 | 878.09 → 867.28 | 31.74 → 31.71 | 10.69 → 10.75 |

Generation saved 143 ms on orders and 451 ms on code. The prompt cost an additional 98 ms and 633 ms respectively. Both phases were slightly slower on multilingual. All three prompt rates fell. Total request time changed by at most 0.6% in either direction. These single pairs cannot establish a reliable performance improvement. Keep the candidate experimental.

Both builds logged one record per eligible down projection and one per Q5 prompt projection. The respective counts were 12,200 and 320 on orders, 14,880 and 640 on code, and 3,920 and 80 on multilingual. Each large prompt batch runs 30 large Q5 projections in the target model and ten additional Q5 projections during draft replay. This is why the server trace includes shapes absent from the target-only audit.

All 2,240 direct token IDs and the output text matched. Both sides accepted 717/914, 650/1,116 and 93/292 guesses respectively. In the separate diagnostics on orders and code, each of the 10,319 short gate fusions per prompt had a corresponding down projection. Across both prompts, every one of the 508,559,360 retained FP32 scores matched direct generation bit for bit. All ten serialized checkpoint hashes matched the previous verified states, including the forced rejections. Multilingual has token and text checks only. Both builds retained the shutdown buffer-size warning on orders and multilingual.

For 16K orders, prompt time would have to fall from 19.98 to 10.24 seconds and generation from 19.14 to 11.37 seconds to hit 1,600 and 90 tokens/s. Isolate the two changes in separate repeated pairs before considering either for a default. [Reproduce the experiment](../validation/gguf/README.md#measure-the-expert-block-and-dense-prompt-projections).

### Direct generation on other models

The [transfer checks](../evidence/qwen4/verification-block-transfer.json) compared the same candidate library with stock llama.cpp on Qwen2.5-1.5B, Qwen3.5-0.8B and SmolLM2-360M. Each model used 512- and 2,048-token prompts, one warmup and three measured requests per length, with 64 generated tokens per request. All 24 candidate requests matched the corresponding stock IDs and text, with zero cached prompt tokens. Speculative decoding was disabled, so these checks establish direct fallback only.

## Draft replay and four-token verification

**Skipping unused draft work saved 1.19 seconds on orders and 1.49 seconds on code.** Almost all the saving came before the first token. The test used the 10-core M5, 32 GB of unified memory, the same UD-IQ4_XS weights, b13044, three guesses and full prompt history. The draft head could propose from 65,536 rows. The target continued to score all 248,320 rows. Each long request generated 1,024 tokens with no cached prompt tokens. These are traced experiments. The installed defaults are unchanged.

### What replay can skip

During prompt ingestion and after verification the draft layer receives tokens and hidden states from the target. Some calls request no output. The next proposal needs the updated keys, values and sparse index, including freshly pooled keys. It does not consume the attention result, feed-forward result or logits of those calls. The [experimental builder](../validation/gguf/build_replay_prune.py) retains the original operations for all persistent writes. It applies only to the pinned single-block Qwen4 draft graph with one sequence, token input, masked hidden outputs and zero output rows. Target graphs and actual proposal calls take their original paths.

A first implementation completed 4K but failed during the second consecutive 2,048-token draft batch at 16K. The input writer still fills the attention selection buffers even when attention is omitted. The allocator checked growth on node sources and missed growing standalone inputs. All 2,048 embedding indices differed from the input before execution, including 604 invalid indices. Synchronizing between batches did not help. The fix exposes the four selection buffers to allocation planning through zero-copy views. The corrected run covered seven full batches plus a 2,044-token batch on orders, and fifteen full batches plus a 2,044-token batch on code. Failed builds are excluded from timing results.

### Matched replay results

Both sides use the expert-only Metal library, the same rebuilt llama library and the original dense layout. The only switch is `MP_DRAFT_REPLAY=all`. Orders ran with replay pruning first. Code ran with the control first. Each row is a single fresh request, so small differences can be run variation.

| Prompt | Replay | Prompt tokens/s | Generated tokens/s | First token | Wall time |
| --- | --- | ---: | ---: | ---: | ---: |
| 16K orders | Original | 827.22 | 53.05 | 19.81 s | 39.10 s |
| 16K orders | Cache writes only | 878.56 | 53.12 | 18.65 s | 37.91 s |
| 32K code | Original | 813.66 | 42.50 | 40.28 s | 64.36 s |
| 32K code | Cache writes only | 844.09 | 42.57 | 38.84 s | 62.86 s |

Prompt rates rose 6.21% and 3.74%. The large Q5 projection count dropped from 320 to 272 on orders and 640 to 544 on code. All 80 and 160 target prompt attention calls remained. Both pairs matched the direct answer IDs and text, verification widths, proposal counts and acceptance totals (717/914 and 650/1,116). These checks do not establish identical draft logits or untested sampling behavior.

The server reported 2.27 s and 3.06 s of proposal time with pruning. Subtracting that entire time while holding proposal acceptance and the remaining work fixed gives 60.23 and 48.78 generated tokens/s. These are estimates. At 90 tokens/s the 1,023 timed tokens get 11.37 s in total. Reaching that goal requires cheaper target verification per accepted token, more accepted tokens per pass, or both. At 1,600 prompt tokens/s the corresponding prompt budgets are 10.24 and 20.48 s.

[Replay and verification commands](../validation/gguf/README.md#separate-the-expert-block-dense-layout-and-draft-replay)

### Which replay changes helped?

The 4K multilingual input isolated each step. Each stage includes the preceding changes. The first three apply only to large output-free draft batches. The last also handles short catch-up batches during generation.

| Draft work removed | Prompt tokens/s | Generated tokens/s | Wall time | Large Q5 calls |
| --- | ---: | ---: | ---: | ---: |
| None | 854.61 | 32.03 | 10.76 s | 80 |
| Unused feed-forward and output work | 885.60 | 32.15 | 10.57 s | 70 |
| Sparse selection and attention | 901.26 | 31.83 | 10.55 s | 70 |
| Query projection | 918.07 | 31.65 | 10.50 s | 68 |
| Same pruning on short catch-up batches | 915.22 | 32.48 | 10.36 s | 68 |

Every stage matched all 192 direct IDs and the text, with 93/292 proposals accepted. The original draft graph produced the known compute-buffer size warning at shutdown on 4K and 16K. The pruned runs did not. The 4K test has no separate full-score audit. The table reports one measurement per stage in order, with tracing enabled. Different trace volumes and warm caches can affect small differences.

### Verification kernel screen

The [four-round screen](../evidence/qwen4/verification-teams.json) varies the output rows owned by each SIMD group and the number of SIMD groups per threadgroup. The K traversal, quantized weights, accumulator and reduction order stay fixed. Each schedule ran 16 warmups and 65 timed samples per shape, with the schedule order reversed every other round. All eight output tensors matched the control byte for byte, including smaller projections, short widths and row tails.

| Four-token projection | Rows per SIMD group | SIMD groups | Median time | Change in time |
| --- | ---: | ---: | ---: | ---: |
| Q5, 2,048 × 12,288 | 1 | 2 | 0.582 ms | Control |
| Q5 | 2 | 2 | 0.566 ms | −2.7% |
| Q5 | 4 | 2 | 0.543 ms | −6.7% |
| Q5 | 1 | 4 | 0.588 ms | +1.0% |
| Q6, 2,048 × 248,320 | 2 | 2 | 4.474 ms | Control |
| Q6 | 1 | 2 | 4.735 ms | +5.8% |
| Q6 | 4 | 2 | 5.156 ms | +15.2% |
| Q6 | 2 | 4 | 4.459 ms | −0.3% |
| Q6 | 2 | 1 | 4.547 ms | +1.6% |

The four-row Q5 schedule saved 6.2–7.3% in each round. The large Q6 head used all 248,320 output rows with 32 deterministic weight rows repeated. The smaller 8,192-row head used unique weights. The best large-head Q6 variant lost one round and slowed the smaller head. Keep the existing Q6 schedule.

### Direct fallback checks

With the replay switch enabled and speculative decoding disabled, [Qwen2.5-1.5B, Qwen3.5-0.8B and SmolLM2-360M](../evidence/qwen4/verification-prune-transfer.json) matched stock b13044 on all 24 candidate requests. Each used 512- and 2,048-token prompts, 64 outputs, one warmup and three measured requests per length. No request reused a cached prompt. This checks the expert-only build with replay support on other architectures. It does not test draft execution on those architectures or the later four-row Q5 candidate.

### Expert block versus dense layout

The [split experiment and replay audits](../evidence/qwen4/verification-draft-replay.json) start from the same eight-query attention schedule. Four fresh 16K orders requests ran in the order shown, followed later by the reverse order. Every request matched all 1,024 direct IDs and the output text and accepted 717/914 guesses. The table averages the two reported rates and times for each configuration.

| Change | Prompt tokens/s | Generated tokens/s | First run | Reverse run | Mean wall time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 829.17 | 52.83 | 38.99 s | 39.27 s | 39.13 s |
| Fused expert block only | 830.17 | 53.26 | 38.73 s | 39.17 s | 38.95 s |
| Q5 prompt layout only | 822.05 | 52.99 | 39.25 s | 39.23 s | 39.24 s |
| Both | 826.00 | 53.49 | 38.89 s | 39.07 s | 38.98 s |

The expert block saved 0.18 seconds on average. Its two wall times differed by 0.45 seconds. The dense layout reduced prompt throughput in both orders. The replay experiment uses the expert block with the original dense layout to isolate the cost of replay. It has its own control because rebuilding the draft graph also changes the llama library. All eight split runs logged the shutdown buffer-size warning.

### Four-row Q5 on the full model

The [live comparison and target checks](../evidence/qwen4/verification-four-row.json) use the same rebuilt llama library, cache-only replay, draft limit, expert block and original Q5 prompt layout. Only the Metal library changes. The four-row kernel schedules independent Q5 output rows together when checking four tokens. The full Q6 vocabulary projection is unchanged. The replay-only controls were recorded earlier in the session. These are single runs per configuration, so the size of the effect is uncertain.

| Prompt | Verification | Prompt tokens/s | Generated tokens/s | First token | Wall time |
| --- | --- | ---: | ---: | ---: | ---: |
| 16K orders | Original Q5 | 878.56 | 53.12 | 18.65 s | 37.91 s |
| 16K orders | Four-row Q5 | 883.73 | 55.63 | 18.54 s | 36.93 s |
| 32K code | Original Q5 | 844.09 | 42.57 | 38.84 s | 62.86 s |
| 32K code | Four-row Q5 | 835.68 | 43.82 | 39.22 s | 62.57 s |

Generation rose 4.72% on orders and 2.94% on code. Code prompt throughput fell 1.00%, reducing the wall-time saving to 0.29 seconds on that request. Against the earlier expert-only control with the original draft graph, the two changes together saved 5.54% and 2.77% of wall time. No run reached 1,600 prompt or 90 generated tokens/s.

Each build passed both long target audits. Per build, all 508,559,360 retained FP32 scores matched direct generation bit for bit. Ten serialized state hashes matched the verified reference across the two forced-rejection tests. The new pipeline loaded in both four-row audits. All live output IDs, text and proposal acceptance totals matched the replay controls. The audit does not compare draft logits. Neither four-row run logged the shutdown buffer warning.

With the four-row kernel, even free proposals would yield only 63.08 and 49.97 tokens/s at measured acceptance. Holding proposal time fixed, the rest of generation would need to run 1.76× and 2.41× faster to reach 90. Repeat the paired server tests with reversed order before making a default change.
