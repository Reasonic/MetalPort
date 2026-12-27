# M5 Max findings and MacBook M5 retest plan

This is a local engineering log. Results from the 40-core M5 Max with 128 GB cannot establish performance on the 10-core M5 with 32 GB. Use the base Mac only after the render ends and the resource checks pass. No defaults have changed.

## First, when a Mac is free (added 27 December 2026, end of lease)

These four steps replace the older list below as the starting point. Background: [M5_MAX_FINAL.md](M5_MAX_FINAL.md).

- [ ] **Performance map, about 2 minutes on the Max, longer here.** `python validation/gguf/t_atlas_map.py run OUT.json quick` on the MacBook M5 and the MacBook M2, then `compare` with the M5 Max reference. It needs macOS 26, 5 GB of free memory and an idle GPU. It shows whether the matrix unit's 16-row rule holds on 10 cores and what the M2, which has no such unit, needs instead.
- [ ] **Exact build.** Public `0e98f4b`, `exactStack` and `t_exact_prompt:exactAllRelease` at 16K and 32K, three rounds in rotated order. Require equal token IDs, text and score hashes. Check swap: the model file alone is as large as the MacBook's memory.
- [ ] **Optional build on Qwen4 only.** `t_decode_release:fastTileChain`, speed and quality's perplexity job. It keeps about 1.8 GB more of its own memory than the exact build, which matters at 32 GB. Several of its kernels need the M5's matrix unit, so expect no gain on the M2. The M2 has 16 GB and cannot be assumed to hold this model. Use the small models there.
- [ ] **Threadgroup counts.** Kernels were tuned for 40 cores. Check prompt pieces of 17 to 500 tokens separately, because large tiles leave cores idle there and a 10-core chip may not show the same step.

The Windows laptop cannot run these Metal builds. It stays useful for CUDA reference outputs only.

## Older list

**Exclude `stableMax` from MacBook speed trials.** The Max rejected it on the first request with “Answer or batch boundaries changed”. The CPU simulation missed that failure. Keep the original online softmax rescaling and all correctness checks. The direct replay stores (`skipTransfer`) and shared verification activation sums (`verifyBiasShare`) also failed to save time on either prompt. Revisit replay stores only after counting actual eligible six-node fusions in an untimed diagnostic.

Repeat the [direct public trial](M5_MAX_REUSE.md) of the complete `proofCompactInput` build. The Max saved 565 ms at 16K and 946 ms at 32K versus GitHub `0e98f4b` across ten matched requests. Keep the separate parent comparison below to measure the contribution of input reuse alone.

Use the [discovery priorities](DISCOVERY.md). The long-prompt row reduction `longRowsLaunch` matched all ten Qwen4 pairs, saving 4.44% and 4.60% over the original lab control. Its Qwen2.5 code comparison had a small negative median (−0.04%). Hold the build under the unchanged independent timing rule. Do not promote it or infer a public gain. The 16K expert audit found 320 compact down dispatches, 320 existing fused reductions and no separate weighting opportunity. Avoid a duplicate weighting fusion.

- [ ] **First priority on the base M5** is a direct comparison of [`proofCompactInput`](../validation/gguf/build_compact_input.py) with its parent `longGateLaunch`. Check prepared input dispatch counts and scratch space on the 32 GB device. Verify that small batches, noncontiguous inputs and insufficient space use the original path. Compare both prompt lengths in opposite orders. The incremental Max screen saved 0.88% and 0.78% in four pairs. Check prompt and generation times separately since generation accounted for most of the 16K difference. Require fresh qualification, the three transfer models and seven forced rollback positions on the MacBook.

- [ ] Establish the `longGateLaunch` reference on the MacBook. The Max saved 4.25% at 16K and 4.11% at 32K against the original lab control in ten exact pairs. All three transfer models and all seven forced rollback positions passed. The paired medians saved 506 and 767 ms. At 32K, prompt processing alone saved 395 ms. Run the same transfer tests on the MacBook before considering a device-specific policy.

The four queued MacBook changes already have separate Max results. Each used five exact pairs per prompt length against the lab control. Resume the MacBook checkpoints on the MacBook itself.

The [public comparison](M5_MAX_REUSE.md#long-block-prefetch-and-earlier-submission) of `longGateLaunch` also passed both thresholds, saving 4.15% and 4.28% on the Max. Prioritize a matched repeat against `0e98f4b` on the MacBook. The fixed and projection-triggered submission rules alone were indistinguishable in ten direct Max comparisons. Revisit the boundary only if the MacBook profile shows a larger submission gap.

| MacBook queue item | Max build | 16K saved | 32K saved |
|---|---|---:|---:|
| Q6 four-row token sharing | `tokenhalf4` | 1.67% | 1.48% |
| Q6 with expert scale reuse | `tokenScale` | 2.06% | 1.84% |
| Q5 header sharing | `headerpairs` | −0.74% | −0.56% |
| Shared expert mask | `maskonce` | −0.16% | −0.08% |

The projection-triggered build `np2launch` qualified on the Max with 3.66% and 3.15% saved over the lab control, matching all three transfer models and seven rollback positions. Against public `0e98f4b` the separate measurements saved 3.48% and 3.24% (413 and 604 ms paired medians). Both scheduling builds merit a direct comparison on each device.

- [ ] Check [long-block prefetch](../validation/gguf/build_long_gate.py) against `np2launch` first. On the Max, unrestricted `np2pipelinedgate` saved 3.89% and 3.38% against lab on Qwen4, but lost 1.04% and 1.37% on shorter Qwen3.5 copy and code tests. The strict independent test rejected it. Keep the unrestricted version disabled. In the follow-up only blocks of at least 1,024 recurrent steps use prefetch. Test both sides of the cutoff, including 1,023, 1,024 and 1,025 steps. Compare the combined result with the original lab and GitHub builds independently.
- [x] Skip repeats of the [adjacent-token Q5 schedule](../validation/gguf/build_q5_nearby.py) on the base M5 for now. It increased Max request time by 0.34% and 0.11%. Independent Q5 strips cost 7.12% and 6.47%, eight-group unpacking cost 3.13% and 0.59%, and Q8 `stripeload` cost 0.18% and 0.28%. Each screen used one pair per length. These are triage decisions only.
- [ ] Keep `np2adaptivechunks` as a fallback if the earlier submission strategy performs poorly on the MacBook. It saved 3.71% and 3.26% versus public on the Max and passed all three transfer checks. Check it independently against the same public commit.
- [ ] Hold `np2parallelrows`. It saved 3.95% and 3.83% against the original lab control but failed a timing check on the independent copy fixture. The [long-prompt variant](../validation/gguf/build_long_rows.py) preserves the short loop and uses grouped reductions alongside long-block prefetch. Require a fresh pass of the full transfer suite before considering a MacBook retest. Compare directly to `longGateLaunch` to isolate any incremental benefit.
- [ ] For Muse, use the [direct protocol](../validation/gguf/muse_direct.py) and the [library isolation probe](../validation/gguf/muse_isolate.py). At 2K, the general Qwen4 verification build and stock generated identical text and token IDs but differed on retained FP32 scores. Do not use that result for performance claims. The native work is the same 128-token direct request on both sides, using the stock chat template. Verify 32 stock server tokens independently. Use the 16K and 32K checks only when the short audit passes. On the 32 GB MacBook, monitor swap during the test and keep a single backend resident.
- [ ] Repeat the Muse 2K scheduling-only control. On the Max, all 15 pairs matched scores but median savings were only 0.11%, 0.07% and 0.25% at 2K, 16K and 32K. For the separate optimized library mismatch, replay the first output row with exactly the same token IDs. Start with stock Metal and test dense projection and attention changes separately. Confirm the first-row digest before spending time on full generation. Recheck all 128 rows if it matches.
- [ ] Start with the earlier GPU submission test. Build `np2earlycommit` and `control` with [build_impact](../validation/gguf/build_impact.py). This isolates changing the first command from 256 to 48 graph nodes, rounded up to the next fusion boundary. Compare draft and verification time separately. Test [np2launch](../validation/gguf/build_projection_submit.py) if the time saved depends on graph size. Watch for extra command overhead on small models. Keep capture and abort callbacks on their original path.
- [ ] Run the [compiled command boundary test](../tests/test_projection_submit.py) before GPU trials. On the base Mac, compare fixed and projection-triggered submission directly with identical weights and alternating order if both qualify. Check whether each win survives short graphs and wide prompts. Comparing two separate runs against the lab control cannot establish which submission policy wins.
- [ ] Recheck the full `np2earlycommit` build against the original lab control. On the Max this passed all ten pairs, three independent models and seven forced rejections. Measure public GitHub separately. For a CPU selector follow-up use [build_worker_schedule](../validation/gguf/build_worker_schedule.py) with `vectorselect` and only the worker binary changed. Retain the full score digest. Require a diagnostic compiled from that same worker source before any selector promotion.
- [ ] Measure `tokenhalf4`, `tokenScale` and `tokenPrompt` with the same controls on the base M5. Capture prompt, generation and target verification times separately. Recheck exact outputs and scores for each.
- [ ] Finish the base M5's interrupted Q5 header sharing run from its own checkpoint, then test the queued expert mask change. Keep the original control, machine and paired order. Never merge Max timings into a partial MacBook run.
- [ ] Capture the MacBook GPU core count, OS, SDK, thermal state, power source, PyTorch and MLX versions. Use AC power. Record memory pressure, swap and peak resident memory. Keep compilation and loading outside the measured request and report them separately.
- [ ] Reproduce the Qwen4-35B-A3B UD-IQ4_XS stock, packed direct and native MTP baselines below. Verify both model files with the [published checksums](QWEN4_BENCHMARK.md). Retain b13044, CPU PLE, batch 4096 and microbatch 2048. Use the [engine setup](QWEN4_METALPORT.md) and the exact experimental settings below.
- [ ] Repeat the [GitHub comparison](M5_MAX_TRIALS.md#matched-github-main-comparison) on the base Mac. Build [public main at 0e98f4b](https://github.com/Reasonic/MetalPort/commit/0e98f4b28528f522e293a07d6e66a3df096ce57f) and the lab revision separately using `python -m validation.gguf.build_engine --source "$src" --release "$stock" --out "$out" --plugin qwen4-mtp --verification q6-q8` in each source tree with different output paths. Use an identical harness and empty-cache input IDs for each pair. Measure the lab baseline and the opt-in Q6 variant separately against the public engine. Keep worker time separate from server latency. If GitHub main moves, start a fresh comparison and keep the old commit label.
- [ ] Repeat the synchronized component profile on both prompt lengths. Compare the ranking of dense projections, experts, attention, recurrent work and the unattributed intervals. Use ordinary unsplit requests to decide performance.
- [ ] Prioritize full-request candidates that clear both Max timing thresholds. Retest a representative negative result for each affected kernel family when the two chips have different bottlenecks. Measure combinations only after their individual effects are known.
- [ ] Retest the earlier `halves2x4` schedule after the token-splitting tests. It won all ten pairs with exact outputs and retained scores. It saved 0.78% at 16K and 0.80% at 32K, below the 3% threshold. Median generation rose from 148.44 to 150.45 and from 120.44 to 122.72 tokens/s respectively. Prompt speed stayed within 0.1%. Keep disabled while comparing the follow-up Q6 variants.
- [ ] Exercise the separate MLX paired expert projection on the base M5 with MLX 0.33.0 in isolation. Compare against the installed MLX version separately. Test the exact paired kernel on both layers before considering any expansion of its device allowlist.
- [ ] Repeat the two-row compact affine projection sweep, especially the two-vector QKV win and the two-vector expert regression. Test odd row counts, unaligned token tails and single-vector fallback. Benchmark whole projections with setup and staging accounted for.
- [ ] Check DeepSeek-R1 and V3 FP8 reuse on the same files, PCG64 inputs and PyTorch 2.14.0. The base M5 already has reference hashes for 44 of the 52 cases. Add the eight V3 long cases at 64, 128, 512 and 2,048 vectors. Keep prior CUDA numerical comparisons separate from Metal byte identity.
- [ ] Test independent models and forced rollback before any promotion. Confirm model-specific optimizations stay behind the optional plugin, unsupported inputs fall back safely and the smaller memory budget never forces a silent change of weights, context or batch size.

The Max lab baseline matched stock output on nine prompts across SmolLM2-360M, Qwen2.5-1.5B and Qwen3.5-0.8B. All three modes agreed on retained scores, including direct fallback when the Qwen4 plugin was incompatible. The separate Qwen4 rollback probe matched direct scores for all seven forced rejection positions. Repeat these checks on each candidate that passes both timing tests.

## Retests queued by Claude, 27 December

Check that the machine is idle first. The MacBook M5 also has a manual hold until its owner lifts it.

| Machine | What it can answer | Run first |
|---|---|---|
| MacBook M5, 32 GB | Whether Max gains carry over to 10 GPU cores | Public `0e98f4b`, `replayFold` and [`exactStack`](../validation/gguf/build_exact_stack.py) in rotating order, five rounds per length |
| MacBook Pro M2, 16 GB | Portability and fallback on an older GPU generation. Do not assume the 35B model fits. | [`transfer_fresh.py`](../validation/gguf/transfer_fresh.py) on the three small models |
| Windows laptop, RTX 4070 | CUDA reference outputs only. These Metal builds do not run there. | Existing CUDA parity fixtures if kernel sources change |

- [ ] `exactStack`: repeat its fusion coverage audit on each Mac before timing. A matched fusion on the Max does not show that it matches elsewhere.
- [ ] [`int8Stored`](INT8_PROMPT.md), optional and not exact: run [`int8_probe.mm`](../validation/gguf/int8_probe.mm) first on the MacBook M5. Continue only if INT8 beats FP16 there and about 1.3 GB of extra memory is free. On the M2, only check that it falls back to exact kernels.
- [ ] [`windowAttention`](WINDOW_ATTENTION.md), optional and not exact: run [`window_attention_check.cpp`](../validation/gguf/window_attention_check.cpp) first on the MacBook M5, then time windows 2, 4 and 8 with the audit build and `MP_ATTN_WINDOW`. Fewer GPU cores may prefer another window. On the M2, only check that it falls back.
- [ ] [`wideVerify`](../validation/gguf/build_wide_verify.py): record target time at every width from 1 to 8 before choosing a draft depth. The best depth may differ by GPU.
- [ ] [`graphCache`](../validation/gguf/build_graph_cache.py): test only where mixed batch widths save time.
- [ ] Skip confidence-based stopping, CPU submission and encoding changes unless [`queue_report.py`](../validation/gguf/queue_report.py) shows the GPU waiting on that machine. On the Max the median wait was 0.00 ms per graph.

## Base M5 checkpoint on 26 December

The first uninterrupted pair per length with `tokenhalf4` matched the local control on output and score digests and verification work. At 16K the request took 37.425 → 37.141 s. At 32K it took 62.305 → 62.045 s. On 32K, verification saved 542 ms but replay took 425 ms longer. These observations need repeats. Do not pool them with the separate Max comparisons or present them as an improvement over GitHub.

## Initial full requests on the M5 Max

Measured 26 December 2026 on macOS 27.3.1 with Metal 4. The control uses the upstream b13044 macOS ARM64 build. The experimental MetalPort build uses the q6-q8 verifier and the Qwen4 MTP plugin at depth 3 with 65,536 draft rows and replay enabled. Prompt 16K is the order-list fixture. Prompt 32K uses b13044 ggml/src/ggml.c. Both generate 1,024 greedy tokens with an empty cache. The server and native engine use different timing boundaries. The server includes loopback streaming and the engine reports worker time. The comparison describes the complete configurations and cannot attribute all savings to a kernel.

| Prompt | Configuration | Prompt tokens/s | Generated tokens/s | Request seconds |
|---|---|---:|---:|---:|
| 16K | Stock direct | 2,223 | 94.07 | 18.25 |
| 16K | MetalPort packed direct, second capture | 3,487 | 91.84 | 15.84 |
| 16K | MetalPort native MTP, first run | 3,186 | 146.69 | 12.12 |
| 16K | MetalPort native MTP, repeat | 3,293 | 149.79 | 11.81 |
| 32K | Stock direct | 2,299 | 91.47 | 25.44 |
| 32K | MetalPort packed direct, second capture | 3,411 | 89.51 | 21.04 |
| 32K | MetalPort native MTP, first run | 3,225 | 120.78 | 18.64 |
| 32K | MetalPort native MTP, repeat | 3,227 | 121.21 | 18.60 |

The earlier packed-direct captures took 16.68 and 21.03 seconds. Direct generation alone was slightly slower than stock. The extra prediction head contributed the large generation gain. Tokens and output text matched stock. Native MTP also matched the pinned reference scores. These initial samples are not a release decision. The longer alternating comparison is recorded separately.

## Where to spend GPU time

The [reuse analysis](M5_MAX_REUSE.md) estimates which fractions of complete requests each change can affect. Repeat the calculation with the MacBook's own traces before choosing which changes to combine.

| M5 Max sampled graph | Dense | Routed experts | Attention | Other including recurrent and sparse |
|---|---:|---:|---:|---:|
| 16K prompt, 2,048-token chunks | 32.5% | 20.6% | 18.6% | 28.3% |
| 32K prompt, 2,048-token chunks | 32.3% | 21.2% | 18.3% | 28.2% |
| 16K verification, four tokens | 41.1% | 14.5% | 4.4% | 40.0% |
| 32K verification, four tokens | 41.6% | 14.7% | 5.1% | 38.6% |

The largest individual dense target is the Q5_K 2,048 by 12,288 projection. Short Q6_K products and the vocabulary projection also matter. Recheck the cost of replay and expert routing on the base M5. Do not attribute an entire fused interval to one operation. The diagnostic trace splits GPU work and adds overhead.

## Isolated kernel replication

- **Qwen4 affine Q4.** Use the pinned [LM Studio weights and fixtures](../validation/affine_reuse/README.md), layers 0 and 38, experts 17 and 187. Against the preceding reuse kernel, compact two-input QKV ran 1.32× and 1.28× as fast. The two-input expert slowed by about 4–5%. All 80 compact comparisons matched the control byte for byte.
- **MLX routing.** Four schedules were screened against the unordered MLX operation with generated routes. On two layers and both distributions, all 92 comparisons matched BF16 output bytes. For 2,048 inputs, pairing routed vectors gave about 1.81× throughput on uniform routes and 1.26× with six of eight slots drawn from 16 hot experts. Test 64 through 2,048 tokens, empty experts, duplicated and odd routes, strided inputs, unaligned output sizes, router overhead and real captured token routes. The isolated test calls the internal kernel directly. The normal paired dispatch remains restricted to its validated device and MLX version.
- **DeepSeek FP8.** Reuse at 2,048 vectors gave R1 dense 26.31 → 10.83 ms and expert 104.85 → 40.77 ms. V3 dense was 26.32 → 10.88 ms and expert 104.82 → 40.68 ms. The controls use identical FP8 weights. No precision was changed. All 52 cases matched their own controls. All 44 cases shared with the [base M5](../validation/fp8_reuse/README.md) matched its input and output digests. The expert microbenchmark directs all vectors to a single expert and excludes routing.

## Acceptance and audit

Use five alternating pairs per length with fixed fresh prompt, target scores, output IDs, prediction work, rejection counts and batch boundaries. Require both timing and variability checks in validation/gguf/improvement_gate.py. Recheck copy and code on SmolLM2-360M, Qwen2.5-1.5B and Qwen3.5-0.8B, including the structured, multilingual and code cases and all seven forced rejection positions. Leave anything incomplete, noisy or numerically different disabled. Keep stock versus speculative comparisons separate from fixed-work kernel trials.

The raw JSON files are saved locally under `.cache/m5max/results/`. The [trial ledger](M5_MAX_TRIALS.md) records individual changes, partial progress and which ones need further testing. Scripts and benchmark sources stay in the local workspace. No rental endpoint or account details are needed for reproduction.

## Trial map for the MacBook

The first discovery round uses `longGateLaunch` as the screen control. Skip `proofAlignedQ8`, `proofQueryInputs` and `proofGraphWalk` on the MacBook unless exposure changes. Combining adjacent weight loads slowed both lengths. Keeping converted queries resident helped only 32K. Removing the unused graph traversal saved under 0.2% in both screens.

Measure these candidates only if the [trial ledger](M5_MAX_TRIALS.md#short-experiments) warrants a transfer. They have CPU tests. Their shapes describe eligibility and do not prove GPU dispatch.

| Candidate | Idea | What to verify |
|---|---|---|
| [proofCompactInput](../validation/gguf/build_compact_input.py) | Convert IQ4 expert inputs once alongside the route map | Verify packed GLU, descriptors, ID and converted regions are disjoint. Include conversion cost. |
| [normGate](../validation/gguf/build_norm_gate.py) | Fuse RMS, gamma, sigmoid and multiply on wide prompt grids | Check dispatch counts with `normGateAudit` first. Test the uninstrumented variant only on covered graphs. |
| [proofRouteHoles](../validation/gguf/build_route_holes.py) | Batch missing-route checks by assigning one lane per slot | Exercise sparse and all-missing tails and check zeroed slots byte for byte. |
| [q8TailPanel](../validation/gguf/build_discovery_q8_tail.py) | Decode only valid rows in narrow Q8 output tails | Verify the 8,192 × 260 projection, partial token tiles and 1–16 remaining outputs. |

These changes are independent experiments. Match the builder and mode to the corresponding [ledger](M5_MAX_TRIALS.md) row before retesting. If the same MacBook experiment already has five valid pairs at both lengths, use that decision unless the implementation or profile has changed.

| Mode | What changes | What to measure on the 10-core Mac |
|---|---|---|
| `headerpairs` | Share high bits and scale metadata for Q5_K verification | Finish the pending base trial. Max completed 10 pairs with identical work and was 0.74% slower at 16K and 0.56% slower at 32K. Check whether bandwidth saved offsets barriers on the smaller GPU. |
| `maskonce` | Load a route mask once across cooperating SIMD groups | Max passed all ten output comparisons. Median time rose 0.16% at 16K and 0.08% at 32K, both within the observed variation. Keep disabled and check the already queued base run. |
| `exchange2`, `exchange4` | For a single 256-feature Q6_K block, each SIMD half fetches two token columns and exchanges them with its peer to reconstruct four. | Compare against `halves2` and `halves2x4` as well as the current control. Check whether the extra shuffle outweighs the reduction in activation reads. Verify 4 and 8 inputs, padded strides and fallback on other widths. Max saved 0.88% and 0.87% with two groups, 0.58% and 0.83% with four. Only the two-group schedule beat twice the observed variation on both lengths. |
| `featurepair`, `featurequad` | Stream four Q5_K activation vectors at a time across two rows. Keep separate low and high sums per row, preserving the feature order. | Compare each with the standard verifier and its matching schedule (`reorder2` or `quad2`). Check register use and spills on the 2,048 × 12,288 projection. Test partial groups of K blocks, padded input columns and both verification widths. The four-column Max trial was 5.79% and 4.45% slower. Deprioritize it. The two-column case is separate. |
| `activeTiles`, `tokenTiles` | Restrict expert input loads and stores to 16-row tiles that participate in the multiply. Run alone and with `tokenPrompt`. | Max `activeTiles` increased worker time 0.51% and 0.21%. With the combined prompt plan `tokenTiles` saved 1.90% and 2.31% over lab. Verify all route counts, including the last nonempty tile. Check that barriers and all weight reads stay uniform and that score digests match the reference. |
| `cohort2`, `cohort4` | Map two or four scalar Q5 verification groups onto a common set of output rows. | Compare the original scalar arithmetic with changed row and token addresses. Check both verification widths and fallback on partial row tiles. Max `cohort4` was slower by 0.18% and 0.06%, both within observed variability. Measure complete requests before pairing with Q6. |
| `keepbits`, `keepbits2` | Keep Q5_K high bits and coefficients in registers across four 64-feature prompt steps. | Test four-step and two-step unrolling against the same verifier. Check register use, repeated high-bit loads and full prompt time. The CPU checks passed on the pinned source. Both variants are queued. |
| `compact16`, `save`, `censusQ6` | Share an expert routing plan during prompt processing or verification. The diagnostic combines both with Q6 row sharing and counts launches. | Check actual dispatch counts on each chip. Run any promising combination again without counters using `build_reuse_bundle` before drawing timing conclusions. |
| `routetail`, `routelate`, `censusTail` | Use the upper half of the private FP32 GLU allocation for the route map when the compact kernel stores half values. The late variant waits until the gate input is retired before clearing missing routes. | On Max, `censusTail` reached 320/320 and 640/640 joint prompt calls in all five repeats. The counter-free `routelate` saved 0.01% and 0.63%. The `routetail` variant saved 0.07% and 0.69%. Confirm the map fits, protect the output and live inputs from aliasing, and compare joint launch counts to `censusQ6`. Check missing routes, noncompact fallback and the final partial tile. Keep instrumented results separate from timing. |
| `pitch128`, `reorder4` | Change Q5 prompt tile width or verification lane order | Both matched tokens and target scores on Max. The wider prompt tile increased median request time 0.43% at 16K and 0.27% at 32K. Lane reordering increased it 0.82% and 0.67%. Defer both unless the base profile differs. Check reduction order and unaligned tails on any retest. |
| `swapgrid`, `pairedtiles` | Change scheduling or alternate staging buffers for fused experts | Both matched all ten comparisons. On Max, `swapgrid` increased median time 0.70% at 16K and 0.53% at 32K. `pairedtiles` increased time 0.28% and 0.21%. Check threadgroup memory limits if the base chip has a different profile. |
| `routes4cols4`, `routes8cols4`, `routes4cols8`, `routes16cols2` | Schedule bands of expert routes and output columns close together | Verify the four grid orders with tests/test_expert_bands.py. Test irregular counts, empty experts and the last partial column. Compare to the current schedule, including routing. |
| `iq4scale8` | Read IQ4_XS scale metadata once per 256 weights in fused gate and up projections. Shift out the signed scale for each 32-weight step. | Test signed extremes, group transitions, neighboring blocks and the unchanged Q4_K path. Verify that IQ4_XS launches on the fixture. Record register pressure and total time. Max saved 0.61% and 0.58% with identical retained scores. |
| `halves2x4` | Assign the second half of each SIMD group to additional output rows on single-block Q6_K projections. | Record dispatch counts for 256 input features, verification time and peak memory. Compare the four-group tile against the base verifier. See the retest priority above. |
| `tokenhalf4`, `tokenhalf2` | Use the same Q6_K rows in both SIMD halves. Each half handles two tokens, reducing the number of activation values held per lane. | The four-row version won ten pairs against the lab control on Max, saving 1.67% and 1.48%. The two-row version saved 1.59% and 1.38%. Prioritize the same source on the MacBook. Check 4 and 8 columns, padded strides and fallback on longer inputs. |
| `pair2g1`, `pair2g4` | Keep the adjacent Q6 two-row shader fixed and change only the number of SIMD groups per threadgroup. | Compare one and four groups to the two groups in `neighborPair2`. Verify four-column and eight-column inputs. A 260-row input must fall back for four groups. Test a promising width with expert routing only after its independent screen. |
| `halfPlan2`, `neighborPlan2`, `neighborPrompt2` | Keep the Q6 two-row selector and compare split versus adjacent token pairs with prompt and verification routing. The last mode shares only the prompt plan. | Max `neighborPlan2` saved 2.63% and 2.68% against lab in ten exact pairs. Check `tokenhalf2` and `neighborPair2` separately first. Compare `halfPlan2` directly with `neighborPlan2` for lane order and the two neighbor builds for verification routing. Recheck four- and eight-column inputs and row tails. Keep separate measurements against the unchanged engine. |
| `neighborPair4`, `neighborPair2` | Place token pairs in adjacent SIMD lanes to keep columns 0 and 1 local and exchange only columns 2 and 3. | Max `neighborPair4` saved 1.55% and 1.33% over lab. `neighborPair2` saved 1.84% and 1.55%. Compare with the respective four-row and two-row `tokenhalf` build and control. Test the same verifier widths, activation pitches and positive zeros in odd reduction lanes. |
| `tokenScale` | Combine `tokenhalf4` and `iq4scale8`. | On Max this saved 2.10% and 1.90% against GitHub, 2.06% and 1.84% against lab. Repeat both comparisons separately on the MacBook. Check generator time as well as prompt speed. |
| `tokenPrompt`, `tokenVerify`, `tokenPlan` | Apply prompt routing, saved verification routes or both to `tokenScale`. | Max `tokenPrompt` saved 2.50% and 2.64% against GitHub and 2.17% and 2.31% against lab. Max `tokenVerify` saved 2.22% and 2.20% against lab. Max `tokenPlan` saved 2.55% and 2.61% against GitHub and 2.49% and 2.64% against lab. Keep the same arithmetic, output alias checks and private scratch bounds. Verify that the compact and fallback gates both use the same IQ4 scales. Check the full timing against control and repeat a winner against `tokenScale` directly. |
| `stream2` | Stream dense Q8 tiles | On Max, request time rose 0.91% at 16K and 0.07% at 32K. Check peak memory and projection time only if the smaller GPU profile warrants a retry. |
| `valuequad` | Overlap independent attention value reads | Request time rose 0.28% at 16K and fell 0.35% at 32K on Max. Keep both lengths in the MacBook test and check exact output at partial pages. |
| `split*`, `joint5_*`, `twin*`, `planes*` | Repack weight panels without a precision change | Include one-time pack time and working-set growth. Skip layouts that force swapping on 32 GB. |

The M5 Max uses an isolated opt-in build. The paired expert grid test changes workgroup order only. The CPU tests cover irregular grid dimensions, reject unexpected source layouts and check that the math after the launch is unchanged. Run the full numerical and timing suite before any real deployment.

## Short experiments before full qualification

Use the [screen results](M5_MAX_TRIALS.md#short-experiments) for prioritization. On the Max, the first reference is `neighborPlan2`, which had the largest minimum paired savings over lab at selection time. Its separate GitHub comparison saved 2.61% and 2.37% (310 and 442 ms per request). Model, settings and generated outputs were identical across all ten pairs. A different combined build performed better at 32K. The data do not establish one winner for every length or device.

- [ ] Profile the selected combined build on the MacBook using `build_impact` with `traceNP2`. Compare it with `control` in that builder, which reproduces `neighborPlan2`. Never use the instrumented build for a timing claim. Confirm both prompt and target-verification component shares. Empty intervals can include measurement overhead.
- [ ] Test full requests with one incremental change per build. For example, `np2quad2` decodes a Q5 block across four token columns with two output rows per SIMD group. The four-token `np2quad2` test failed the retained-score check during the first 16K pair on the Max. Keep it disabled. Before any retest, isolate the first divergent reduction and verify it with the pinned input and score digests.
- [ ] Each [screen](../validation/gguf/impact_policy.py) starts with one fresh pair per length, with opposite orders at 16K and 32K. Give borderline changes a second round with both orders reversed. Defer weak changes. The first pair can be noisy, and deferral is provisional.
- [ ] For promising candidates discard all screen times from qualification. Start five fresh alternating pairs at each length against the original lab control, then apply the unmodified output, timing, independent model and rollback checks. Benchmark public GitHub separately. Do not promote a screened variant alone.

The ranking uses measured time spent in each relevant phase, plus explicit engineering estimates of the chance of improvement and recoverable fraction. These estimates are prioritization heuristics. A failed screen reduces the priority of related variants. On the base Mac, rank again from local traces and avoid assuming the Max ordering applies.

### Later Max screening decisions

- [ ] If the base M5 shows high CPU graph-planning time, inspect fusion prefix checks first. `pairFilter` skipped impossible two-op sequences, saving 0.58% / 0.48% in one Max screen. Folding the sigmoid-weighted shared branch into its residual add saved 0.30% / 0.48%. Neither cleared the discovery threshold. Keep the results separate.
- [ ] Avoid dense FP16 input staging. Earlier Q5 and Q8 activation conversion changed seven FP32 checks. Do not infer its safety from the success of the expert-only conversion.
- [ ] Keep the Q6 byte unpack and Q5 vector group reduction disabled. The former changed retained scores, and the latter failed the exact answer or batch test. SIMD route voting failed at context creation, so it has no speed result.

### Q5 register operand feasibility

The M5 Max runtime compiler required one SIMD group per cooperative input and matching input element types. The original four-group shared operand is unavailable through this API on the test system. The legal [single-group specialization](../validation/gguf/build_register_specialized.py) assigned four disjoint 16-column panels to the four groups in the same host grid. Both requests matched the reference quality checks but were **20.00% and 18.66% slower**. Drop this design. The result includes the different work partition and scalar weight addressing. It does not isolate the cost of using registers. A two-stage scratch handoff remains a valid fallback. Do not repeat the Max run on the MacBook without a new assignment of work.

- [ ] Trace CPU per-layer embedding preparation, GPU work in flight and exposed wait at first use for four-token verification on the base M5. Log the prefetch flag and actual rows. A 1% saving on the Max requires about 0.37 ms / 0.47 ms per cycle at 16K / 32K with 306 / 373 cycles. Recompute from base timings before attempting overlap. See [the staging evidence](DISCOVERY.md#cpu-embedding-staging).

### Short convolution during verification

- [ ] Recheck [replayFold](../validation/gguf/build_replay_fold.py) against the frozen longGateLaunch reference at 16K and 32K. The Max screen improved four of four exact pairs. Median paired savings were 117 ms / 160 ms, mainly during decoding. These pairs only selected the candidate. Check the [full results](M5_MAX_TRIALS.md) before drawing conclusions.
- [ ] Count eligible short windows and adjacent history writes separately. Verify nonadjacent updates, extra consumers, alias guards and forced MTP rejection at all seven positions. Compare a combined build against compact expert inputs separately before considering integration. The two experiments share a parent so their percentages cannot be added.

- [ ] The [combined builder](../validation/gguf/build_compact_replay.py) and [source checks](../tests/test_compact_replay.py) are ready for a new cohort if both component builds qualify. The builder's control reproduces proofCompactInput, and the untimed compactReplayAudit must observe both PREPARED prompt dispatches and REPLAYFOLD verifier dispatches. Revalidate the control manifest and exactness before measuring compactReplay against it. This comparison cannot use the fixed longGateLaunch worker for incremental claims. CPU checks alone establish neither execution nor speed.

- [ ] Before pairing attention queries, measure exact address-group reuse in a separate untimed pass. Compare counts with the [CPU counter](../validation/gguf/sparse_reuse.py) using packed 32-bit rows within a single layer and sequence. Retain aggregate counts only. Recompute the [coverage gate](DISCOVERY.md#coverage-gate-for-adjacent-sparse-requests) on the MacBook. No production selector is enabled.

The independent replayFold build passed all ten full Max comparisons against the original lab reference. It saved 584 ms at 16K and 983 ms at 32K (4.92% and 5.26%). All three independent models passed their checks, including the seven forced rejection positions. These timings include earlier changes. The separate four-pair screen above isolates the convolution change. The [GitHub comparison](M5_MAX_TRIALS.md#matched-github-main-comparison) uses new pairs.

For the paired build's untimed run, call `build_compact_replay.coverage(lines, verify_tokens=4)` on each request separately. The parser rejects fallback-only expert preparation, invalid history lengths and short replay hits that miss four-token verification. Record how many writes cover all history, just the last three rows, or no cache at all. Use the uninstrumented build for timings.

- [ ] For [panelDrain](../validation/gguf/build_panel_drain.py), verify the compact gate and down dispatches before considering a MacBook trial. The 8 KiB shared output workspace introduces two barriers for descriptors with more than 32 assignments. The pinned tests cover 1–64 assignments, tails, padded IDs and large offsets. The original 16 KiB eligibility threshold and noncompact allocations remain unchanged. Defer if the Max shows only a small or mixed signal.

- [ ] Keep the incremental compactReplay comparison separate from the Max aggregate qualification. The latter tests both changes together against their shared longGateLaunch parent. The incremental trial must hold compact expert preparation fixed on both sides and change only the verification convolution.
- [x] Defer panelDrain, streamInject and mapTickets on the MacBook. Their [paired screens](M5_MAX_TRIALS.md) showed no consistent end-to-end saving on the Max.

- [ ] Hold compactReplay after its Qwen2.5 code regression. Before a new trial, separate encoder time from GPU time on the dense graph. Count fusion checks, selected kernels and rejected patterns. All five pairs were slower, so retain the original acceptance rule. No GitHub comparison was run for the combination.

- [x] Exclude q8Outer. The four-token Q8 CPU vector arithmetic test used contraction disabled. The device changed the answer or batch boundaries on its first 16K request. No timing from this test is valid. Do not infer that scalar and vector expressions compile to the same arithmetic on the GPU.

- [x] Exclude q5Payload. The address tests passed, but the retained GPU scores changed. Defer pipelineReady and verifyRouteSums because both cost time at both lengths.
