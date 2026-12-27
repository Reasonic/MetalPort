# From faster kernels to faster requests on the M5 Max

The short convolution build cut median paired request time by **5.03% at 16K and 5.05% at 32K** against [GitHub 0e98f4b](https://github.com/Reasonic/MetalPort/commit/0e98f4b28528f522e293a07d6e66a3df096ce57f). It recorded higher generation rates than the compact input build, which recorded higher prompt rates. Each build won ten independent pairs against public MetalPort. Each run used the same Qwen4-35B-A3B UD-IQ4_XS weights, MTP depth 3 and 1,024 generated tokens. Tokens, text, retained scores and proposal work matched exactly.

| Build | Prompt | Public → experimental prompt tokens/s | Public → experimental generated tokens/s | Median request time | Median paired saving |
|---|---|---:|---:|---:|---:|
| Short convolution | 16K | 3,283.3 → 3,418.6 | 149.0 → 158.6 | 11.857 → 11.252 s | 5.03% (596 ms) |
| Short convolution | 32K | 3,221.0 → 3,351.3 | 120.6 → 128.5 | 18.666 → 17.746 s | 5.05% (944 ms) |
| Compact input | 16K | 3,291.9 → 3,475.9 | 149.1 → 155.8 | 11.844 → 11.280 s | 4.77% (565 ms) |
| Compact input | 32K | 3,223.8 → 3,404.0 | 121.1 → 127.2 | 18.619 → 17.673 s | 5.08% (946 ms) |

The two builds ran in separate sessions against the public reference. The 32K difference in paired savings is only 2 ms. These trials cannot establish a head-to-head winner. The median of paired differences can differ from the difference between the two medians.

## Where the short convolution helped

The [short convolution](../validation/gguf/build_replay_fold.py) keeps a channel's inputs in one thread while it processes overlapping windows. The verifier can skip a transpose. When the graph allows it, the same dispatch also writes the next history. The four selection pairs used the same longGateLaunch parent as the compact input test. Positive numbers mean less time.

| Prompt | Run order | Prompt saved | Target verification saved | Total generation saved |
|---|---|---:|---:|---:|
| 16K | Parent first | −10.9 ms | 110.5 ms | 110.6 ms |
| 16K | Candidate first | 0.9 ms | 109.7 ms | 133.9 ms |
| 32K | Parent first | 0.6 ms | 137.6 ms | 193.2 ms |
| 32K | Candidate first | 19.1 ms | 153.5 ms | 106.4 ms |

Target verification is part of generation. Its time fell in both orders at both lengths. The compact input test showed its clearest effect during 32K prompt processing, where it saved 137.6 and 142.5 ms.

The [combined build](../validation/gguf/build_compact_replay.py) cleared the first screen against the shared longGateLaunch reference. At 16K it saved 70.7 ms during prompt processing and 129.6 ms during generation. At 32K it saved 143.9 ms and 154.1 ms respectively. Those are single selection pairs (1.77% and 1.67% less request time). Only [fresh full comparisons](M5_MAX_TRIALS.md) count toward qualification. Measuring the incremental gain over either individual component requires a separate reference.

**The combined build is on hold.** It saved 683 ms (5.75%) and 1,083 ms (5.81%) in ten fresh pairs against the original lab control. Qwen2.5-1.5B code then took longer in all five pairs. The median cost was 0.836 ms (0.28%). All output checks and seven forced rollback positions passed. Neither of the new kernels targets the dense Qwen2.5 graph. The timing regression remains unexplained. The unchanged transfer rule stopped the GitHub comparison.

## Reuse expert inputs across routes

The [compact input build](../validation/gguf/build_compact_input.py) converts a prompt activation once, using the same half precision the expert kernel already consumes. It uses unoccupied space after the compact GLU data and route metadata. The original dispatch remains available when the input layout or scratch space does not qualify. The 2,044 and 2,048 token CPU checks leave 8,296,596 and 8,312,840 bytes after reserving the full route table, including per-expert padding.

The four selection pairs against `longGateLaunch` saved **0.88% at 16K and 0.78% at 32K**. At 32K the prompt saved 138 and 143 ms across both orders. At 16K the prompt lost 20 ms in one order and saved 73 ms in the other. The path needs at least 256 tokens, so the 16K generation difference cannot be credited to the conversion. The [dispatch audit](../validation/gguf/build_prepared_audit.py) still needs a separate untimed device run.

Against the **original lab control**, the complete build saved 5.10% (605 ms) and 5.22% (973 ms) across ten fresh exact comparisons. Independent SmolLM2, Qwen2.5 and Qwen3.5 checks passed, including forced rollback at seven positions per model. This comparison includes the earlier projection, recurrent and submission changes.

## Long-block prefetch and earlier submission

The earlier [long-block build](../validation/gguf/build_long_gate.py) preloads recurrent parameters only for blocks of at least 1,024 steps. It also includes the projection, expert and submission changes.

Each side used Qwen4-35B-A3B UD-IQ4_XS with MTP depth 3 and 1,024 generated tokens. All ten fresh pairs had identical tokens, text, retained scores and proposal work. Three independent models and all seven forced rollbacks passed. The wider prefetch policy had failed the independent model test.

| Prompt | Public → experimental prompt tokens/s | Public → experimental generated tokens/s | Median request time | Median paired saving |
|---|---:|---:|---:|---:|
| 16K | 3,291.4 → 3,423.8 | 148.7 → 155.4 | 11.864 → 11.371 s | 4.15% (493 ms) |
| 32K | 3,224.1 → 3,354.0 | 120.6 → 126.9 | 18.655 → 17.834 s | 4.28% (796 ms) |

The [direct schedule comparison](M5_MAX_TRIALS.md#direct-comparison-of-np2launch-against-np2earlycommit) found no reliable difference between triggering the first command on a large projection and using a fixed 48-node boundary. The projection trigger saved 0.12% at 16K and cost 0.08% at 32K. Both effects were smaller than the paired median absolute deviations. Further tuning of the boundary is a lower priority than reusing weights.

The three measurements below use the same 40-core M5 Max. They exercise different software paths. Only the last comparison measures a change over [public MetalPort 0e98f4b](https://github.com/Reasonic/MetalPort/commit/0e98f4b28528f522e293a07d6e66a3df096ce57f).

| Measurement | What ran | What the result covers |
|---|---|---|
| 2.43× dense and 2.57× expert | [DeepSeek-R1 FP8](../validation/fp8_reuse/README.md), 2,048 generated input vectors with resident weights | One projection or one expert receiving every input. Qwen4 GGUF never calls this FP8 implementation. |
| 1.81× uniform and 1.26× skewed | Two [MLX affine Q4](../validation/affine_reuse/README.md) Qwen4 layers, generated routes, 2,048 vectors, eight choices per vector | Time from supplied routes through gate, up, SwiGLU and down versus an unordered MLX implementation. The model router, attention, other layers and token generation are outside the measurement. |
| 2.50% and 2.64% less worker time | Qwen4-35B-A3B UD-IQ4_XS with the experimental `tokenPrompt` Q6_K verification, IQ4_XS scale reuse and shared prompt routing | Five paired fresh 16K requests and five 32K requests versus the public Q6/Q8 verifier. Both used MTP depth three, replay, identical weights and prompts, and 1,024 greedy outputs. Loading and tokenization are excluded. |

## Measured change over GitHub

The early Q6 row-sharing experiment saved 0.56% and 0.74% at 16K and 32K. Splitting tokens between the two halves of the SIMD group instead saved 1.67% and 1.27%. Combining this second schedule with prompt expert scale reuse saved 2.10% and 1.90%. The following independent comparison includes compact prompt routing as well. Each experiment has its own public controls. Do not add the percentage changes.

| Prompt | Public → combined prompt tokens/s | Public → combined generated tokens/s | Median worker time | Median paired saving |
|---|---:|---:|---:|---:|
| 16K | 3,290.1 → 3,351.8 | 148.5 → 153.1 | 11.868 → 11.575 s | 2.50% |
| 32K | 3,224.1 → 3,281.9 | 120.5 → 125.1 | 18.654 → 18.166 s | 2.64% |

The median of the five individual time differences was 296 ms at 16K and 492 ms at 32K. This can differ from subtracting the two medians shown above. Prompt processing saved 92 and 178 ms. Generation saved 203 and 314 ms. The combined build won 10 of 10 pairs with identical output IDs, text, retained scores and proposal work. It remains experimental. The 3% minimum applies to **both** prompt lengths.

Adding shared verification routes to this build (`tokenPlan`) saved **2.55% and 2.61%** over its own public control. All ten matched, with median paired savings of 303 and 487 ms. The differences from the prompt-only routing build are smaller than the observed timing variation. Neither is a clear winner over the other.

## How much work remains after grouping

In the MLX test, grouping by expert alone achieved 1.59× on uniform routes and 1.12× on skewed routes. The paired implementation versus grouping alone was **1.14× and 1.12×**, or **12.1% and 10.8% less time**. This comparison includes the paired implementation's scheduling and activation sums. These are ratios of measured medians for identical routes and byte-identical BF16 output across layers 0 and 38. The two schedules ran separately.

The [GGUF prompt kernel](../metalport/gguf/expert_pair.metal) already processes up to 64 routed inputs together, shares decoded weights, and fuses the gate and up products with SwiGLU. Verification usually handles just four tokens. Previous [Qwen4 route samples](QWEN4_VERIFIER.md#expert-reuse-and-short-q4-projections) on the base M5 found about 20–21 distinct experts in 32 slots. This leaves far fewer opportunities for repeated weight reads than sending 2,048 inputs to one expert.

## Estimate the size of the opportunity

Multiply the share of the request spent in a phase by the share of that phase spent in the operation. For a local speedup of *s*, multiply that exposure by *1 − 1/s* to estimate the fraction of request time saved. This assumes no additional costs or changes elsewhere.

| Estimated share of worker time | 16K orders | 32K code |
|---|---:|---:|
| All prompt experts | 8.64% | 11.54% |
| All verification experts | 6.71% | 5.38% |
| Dense projections during prompt and verification | 32.71% | 32.82% |
| ↳ Q5_K 2,048 × 12,288 across both phases | 9.66% | 9.76% |
| ↳ Q6_K 256 × 8,192 during verification alone | 3.79% | 3.14% |

These estimates use separate phase fractions from the [sampled component profile](M5_MAX_RETEST.md#where-to-spend-gpu-time) and phase times from the five unsplit lab runs at each length. The profile splits command buffers and samples representative 2,048-token prompt and four-token verification graphs. It introduces overhead. The indented rows are subsets of dense work. Target verification is part of generation. Replay time can overlap prompt accounting.

If every GGUF prompt expert inherited the additional MLX savings after grouping, the estimated request savings would be **0.94–1.04% at 16K and 1.25–1.40% at 32K**. This is a sensitivity calculation. GGUF weight formats and reduction paths differ. The measured Q6 change above affects a different, smaller slice of the request. To save 3% across both lengths through dense projections alone would require roughly 9.2% less time across those projections, or about 31% less time in the largest Q5 product alone.

## What reached the GGUF engine

An instrumented run combined compact prompt routing, saved verification routes and Q6 row sharing. The counters below were identical across five workers per prompt. They count host selections, without measuring GPU duration. The 40 target layers in the GGUF pack have IQ4_XS gate and up weights and Q4_K down weights. The draft layer has Q5_K expert weights.

| Prompt | Joint prompt / observed prompt pairs | Joint verification / observed short GLU paths | Short Q6 selections |
|---|---:|---:|---:|
| 16K | 208 / 320 | 12,239 / 12,239 | 24,320 |
| 32K | 416 / 640 | 12,803 / 14,919 | 29,680 |

Initially only 65% of counted prompt expert pairs used the joint path. The rest still fused gate, up and SwiGLU. They did not share the routing plan with down.

The follow-up [scratch placement experiment](../validation/gguf/build_route_tail.py) uses the spare half of the private GLU buffer for the routing plan. It delays clearing missing routes until the gate inputs have retired, so the destination can reuse their allocation. It checks capacity, layout and overlap with live tensors. The graph already used half-width private activations for this path. This change introduces no new rounding.

In five diagnostic workers per length this raised prompt routing reuse to **320/320 at 16K and 640/640 at 32K**. Short verification counts stayed unchanged. The 32K fixture still had 2,116 short GLU fallbacks per worker. Reaching every observed prompt call removed repeated routing work, but each gate and down projection still has to run. The counter-free `routelate` timing below shows how small the gain can be even with complete coverage.

These are separate, uninstrumented trials against the lab control, five matched pairs per length. Positive numbers mean time saved. The phase medians are independent and do not have to sum to the overall median.

| Change | 16K request | 32K request | Observation |
|---|---:|---:|---|
| Q6 row sharing | +0.78% | +0.80% | Verification saved 89 and 140 ms. Prompt time barely changed. |
| Compact prompt routing | −0.23% | +0.30% | Prompt work saved 26 and 56 ms. Generation took 51 and 4 ms longer in those pairs. |
| Save verification routes | −0.11% | +0.23% | Verification saved 17 and 44 ms. The full 16K request took 13 ms longer. |
| Share Q6 activation reads, four SIMD groups | +0.58% | +0.83% | The 16K saving was within twice the paired median absolute deviation. |
| Share Q6 activation reads, two SIMD groups | +0.88% | +0.87% | Won all ten comparisons. Median generation rose from 148.46 to 150.92 and from 120.92 to 123.42 tokens/s. Prompt speed barely moved. |
| Group four expert tiles and four column tiles | −0.29% | −0.62% | The new profile still attributed 32.3–32.5% of prompt GPU time to dense work and 20.6–21.2% to experts. |
| Split four Q6 tokens across SIMD halves (`tokenhalf4`) | +1.67% | +1.48% | All ten pairs improved. Median paired savings were 198 and 277 ms, including 193 and 272 ms in target verification. |
| Read IQ4_XS scales once per block (`iq4scale8`) | +0.61% | +0.58% | Prompt work saved 41 and 97 ms. |
| Combine Q6 token splitting and IQ4_XS scale reuse (`tokenScale`) | +2.06% | +1.84% | Median paired worker savings were 244 and 342 ms. Prompt time fell by 42 and 93 ms, generation by 202 and 249 ms. |
| Compact and saved routes with Q6 row sharing (`q6both`) | +1.10% | +1.29% | The three changes together won all ten pairs. They still missed the 3% threshold. |
| Reuse compact scratch and delay clearing unassigned rows (`routelate`) | +0.01% | +0.63% | At 16K, prompt work saved 42 ms while generation took 45 ms longer. The total difference is within noise. |
| Add the compact prompt plan to Q6 and IQ4 reuse (`tokenPrompt`) | +2.17% | +2.31% | All ten requests improved. Median paired savings were 257 and 430 ms, including 89 and 180 ms during prompt processing. |
| Add only verification routing to the Q6 and IQ4 changes (`tokenVerify`) | +2.22% | +2.20% | Median worker savings of 263 and 409 ms, with 217 and 314 ms saved in generation. |
| Add verification routing as well (`tokenPlan`) | +2.49% | +2.64% | Won all ten pairs against the lab control, saving 296 and 493 ms. A comparison with `tokenPrompt` alone needs its own paired test. |
| Skip unused 16-row activation tiles (`activeTiles`) | −0.51% | −0.21% | Adding the same change to the combined prompt path (`tokenTiles`) saved 1.90% and 2.31% over control, with no clear advantage over the simpler combination. |
| Put two Q6 token pairs in adjacent lanes (`neighborPair4`) | +1.55% | +1.33% | Removing a shuffle did not establish an advantage over splitting tokens into two SIMD halves. |
| Place four scalar Q5 columns on the same rows (`cohort4`) | −0.18% | −0.06% | Neither change exceeded the observed variability. |
| Two-row adjacent Q6 plus scales and both routing plans (`neighborPlan2`) | +2.63% | +2.68% | Ten matched wins against lab. Median paired savings were 311 and 500 ms. Verification saved 217 and 308 ms. The first 16K pair saved 3.36%, above the five-pair median. |
| Stream four Q5 vectors across adjacent rows (`featurequad`) | −5.79% | −4.45% | Lower live activation counts did not reduce request time. Leave this schedule off. |

The routing experiments matched outputs, retained scores and verification work at both lengths. The differences between phases can include run-to-run variation. Keep timing decisions on complete requests.

## Checks and follow-up

The [trial ledger](M5_MAX_TRIALS.md) separates measurements against public GitHub from changes against the lab control. A candidate must save at least 3% on both lengths, exceed twice the paired median absolute deviation, win a majority of pairs, retain exact output and scores, and pass independent model and rollback checks. A diagnostic build with counters cannot qualify a change.

Use `python -m validation.gguf.reuse_budget <measurement-folder>` with the two schedule files, two traces and paired public baseline from the M5 Max to reproduce the estimates. The script checks matching route digests, outputs, score digests, fresh request sizes and verification work. The [MacBook checklist](M5_MAX_RETEST.md) describes the controls for a separate base M5 retest.

## What changed in the combined engine

The first set of repeated component profiles used a fixed reference binary. It could detect changes in baseline behavior but could not show which bottlenecks moved after optimization. A new diagnostic build instruments the actual `neighborPlan2` combination after applying the Q6 and expert changes. The control and combined builds matched output, retained scores and prediction work.

| Sampled GPU interval | 16K reference → combined, ms | 32K reference → combined, ms |
|---|---:|---:|
| Expert projections per 2,048-token prompt chunk | 122.18 → 110.88 | 125.89 → 114.51 |
| Q6_K 256 × 8,192 per four-token verification graph | 1.930 → 1.327 | 1.992 → 1.286 |
| Q5_K 2,048 × 12,288 per four-token verification graph | 2.752 → 2.739 | 2.750 → 2.740 |
| Q5_K 2,048 × 12,288 per 2,048-token prompt chunk | 60.73 → 60.74 | 60.28 → 60.28 |

These sampled graphs are split for timing, with extra synchronization. Estimate exposure by multiplying the operation's fraction of a phase by the median phase time of ordinary requests. The largest Q5 projection accounts for about 637 and 765 ms during verification and 510 and 1,032 ms during prompt processing. Empty intervals in the split profile include instrumentation overhead. Only ordinary requests can establish savings.

The combined build still needed about 44 and 59 ms of paired savings to reach the 3% lab threshold. Recovering 8% of that Q5 verification time could cover the gap if the rest stayed unchanged. This is a hypothesis for [short experiments](M5_MAX_TRIALS.md#short-experiments), not a measured improvement.

The direct comparison of `neighborPlan2` against GitHub saved 2.61% and 2.37%. Generated tokens, text, retained scores and verification work matched in five pairs per length. The paired medians saved 310 and 442 ms. These measurements have a different baseline from the 3% lab qualification.

## Spending the next minute of GPU time

The [short experiments](M5_MAX_TRIALS.md#short-experiments) compare a single change with the combined build. We rejected sharing Q5 weights across four verification columns in `np2quad2` as soon as the retained FP32 scores changed at 16K. It has no valid speed result.

The next test let the GPU begin work while the CPU encoded the rest of the graph. In `np2earlycommit` the first command covers 48 nodes instead of 256, ending at a fusion boundary. Later commands still cover 256. The first pair at each length saved 104 ms, of which drafting saved 67 ms at 16K and 70 ms at 32K. Prompt processing changed by only 2 to 3 ms. Those two pairs guided selection and are excluded from the full trial.

The `np2launch` experiment instead submits after the first large narrow projection in the first 64 nodes if there are at least 32 nodes left. This tests whether a rule based on the actual work can transfer to other graph shapes. Both variants leave the Metal arithmetic, model weights and speculation settings unchanged. Both still require exact output checks.

In the follow-up, `np2launch` passed all ten pairs against the lab control and all ten against GitHub. The latter saved **3.48% and 3.24%** with matching work and score digests. Its 16K rates moved from 3,290.0 / 149.5 to 3,350.3 / 156.9 prompt / generated tokens per second. At 32K the corresponding rates moved from 3,223.2 / 121.0 to 3,281.7 / 127.2. Separate baseline runs do not establish that one submission policy beats the other.

### First combined build to qualify on the Max

In fresh full comparisons against the original lab control, `np2earlycommit` won 10/10 pairs. Median paired savings were 3.38% at 16K and 3.11% at 32K. Only the Metal library changed. The table separates the effects of the combined build from the incremental screen above. Each column uses independent paired medians, so the components need not add up.

| Prompt | Total saved | Prompt processing | Target verification | Drafting | Token selection |
|---|---:|---:|---:|---:|---:|
| 16K | 400 ms | 92 ms | 252 ms | 61 ms | −1 ms |
| 32K | 580 ms | 177 ms | 322 ms | 78 ms | −1 ms |

The [independent checks](M5_MAX_TRIALS.md#independent-model-checks) passed on SmolLM2, Qwen2.5 and Qwen3.5. All nine additional inputs matched the baseline output and score digests. The Qwen4 rollback diagnostic retained the direct scores for every forced rejection position from 1 to 7. These results apply to this machine and fixture set. The base M5 still needs its own qualification.

The [independent GitHub comparison](M5_MAX_TRIALS.md#matched-github-main-comparison) also passed. Against public `0e98f4b`, the combined build won all ten comparisons on the same M5 Max and matched the reference scores, text, tokens and verification work. Each request generated 1,024 tokens from an empty cache with the same proposal settings. Model loading is excluded.

| Prompt | Public → combined request time | Median paired saving | Prompt tokens/s | Generated tokens/s |
|---|---:|---:|---:|---:|
| 16K | 11.851 → 11.451 s | 3.37% (400 ms) | 3,290.9 → 3,351.3 | 148.9 → 155.9 |
| 32K | 18.633 → 18.036 s | 3.16% (588 ms) | 3,224.1 → 3,282.1 | 120.9 → 127.1 |

The median paired time saving can differ from subtracting the two median times. The table measures all changes since the public commit together. The short screen isolates the scheduling change.

### Two follow-ups

1. Separate submission latency from GPU execution. Hold the number, contents and boundaries of command buffers fixed. Compare immediate submission with submitting the same buffers in order after encoding. Record CPU submission times and the union of GPU execution intervals. If the gaps are smaller than repeated timing noise, move on. Consider a per-graph cut based on when the GPU has enough queued work to cover encoding the next chunk only if gaps persist.
2. Test greedy token selection independently. The combined build still spends about 347–352 ms choosing and emitting 1,024 tokens, including hashing retained scores. The [CPU probe](../validation/gguf/bench_selector.cpp) tests a vector reduction that rescans only the first winning block. It preserves ties, validates invalid scores and leaves the audit digest on the original bytes. Its synthetic CPU times cannot establish request speed. The worker-only `hostBlockMax` test uses the original control, so its savings cannot be added to those of a Metal build.
