# MetalPort discovery loop

Find work we can remove from a whole request. Prove the change once before tuning it. A faster isolated kernel earns a full request test only if the current model actually calls it.

## Who does what

| Role | Responsibility | Output |
|---|---|---|
| Project manager | Own the ranked queue and the sole measurement worker per machine | The next mechanism, its baseline, expected benefit and decision |
| Research agent | Review shipping engines, papers, release notes and our existing results | A source, the technique, what was measured, conditions and a reason it may fail here |
| Principal AI engineer | Implement one original, portable change and fallback | A standalone builder, pinned source tests and a check for actual execution |
| Evidence reviewer | Independently check coverage, quality, timing and regressions | A decision to drop, investigate, qualify or defer |

One PM assigns the specialist roles when needed. Keep CPU work ahead of GPU work. Do not launch competing GPU workers. Leave the MacBook hold, resource monitor and GPU lock intact. The M5 Max rental ended on 27 December 2026. The operator guide governs the local Mac. The [retest list](M5_MAX_RETEST.md) separates rented Max evidence from MacBook evidence.

## Market research and first decisions

Use public documentation and results for inspiration. Write original implementations without importing competitor code. A [DFlash2 trial](DFLASH2.md) followed on 27 December 2026. Only the techniques transfer between the rows below. Hardware, precision, outputs, model and timing boundaries vary.

| Shipping engine | Evidence | MetalPort decision |
|---|---|---|
| [oMLX](https://github.com/jundot/omlx/pull/6795) | For Muse Glimmer the reported M5 Max cold time to first token at 14,597 inputs went from 10.500 to 9.743 s with normalization and residual fusion. Always enabling it slowed single-request decode by 3.4%. | Trace remaining transfers first. Preserve the short path. Our residual and RMS fusion already exists. Test keeping the projected gate in the tensor calculation until the weighted sum is complete. |
| [Inferrax](https://github.com/erfanzar/inferrax/blob/main/BENCHMARKS.md) | Uses expert memory budgets, overlap and batched prompt work. Its Qwen4 comparisons include affine 4-bit weights. | Trace actual routed intermediates. Try independent sparse reads. Defer streaming experiments on the resident-weight Max unless a trace shows reloads. The [MacBook study](INFERRAX_M5.md) warrants a separate memory-pressure track. |
| [Splash](https://github.com/incoai/splash/releases/tag/1.9.2) | Shape- and chip-specific choices include selective INT8 on M5. See our [dense analysis](SPLASH_DENSE.md). | Test our own choice of dispatch by shape while holding numerical precision fixed. The independent Q5 strip screen lost at both lengths. Move on. |
| [MLX LM](https://github.com/ml-explore/mlx-lm#long-prompts) and [vllm-mlx](https://github.com/waybarrios/vllm-mlx) | Prompt caching, chunking and multi-request batching can reduce repeated work. | Keep warm-prefix and concurrency results in their own workloads. A fresh 16K or 32K request has zero cached tokens. |

The [ds4-metal M5 Max study](https://github.com/ivanfioravanti/ds4-metal/pull/5) reports 1.8–2.1% faster prefill for 8,192-token chunks and 0.8% for 4,096 by changing the execution order of expert work. MetalPort uses 2,048-token chunks here. The earlier grid experiment missed the compact gate and up projection. [The new proof](../validation/gguf/build_expert_locality.py) schedules consecutive panels within one expert run, leaving the arithmetic unchanged. The extra route lookups may outweigh the cache benefit. Defer on a weak result.

## Choose the next test

1. Profile the verified reference at both lengths. Confirm the actual operation, layout and dispatch frequency. Look for duplicate work first. If the operation is already fused or absent, drop the idea at this stage.
2. Rank with the [discovery policy](../validation/gguf/discovery.py). Use the smaller of the two estimated milliseconds exposed, multiplied by the plausibly recoverable fraction and confidence, divided by minutes to prove it. Those inputs are estimates. Do not report them as speedups.
3. Record one mechanism, one control, one expected outcome and one disqualifier. Check both the ledger and earlier builders before implementing. Never fill spare time with parameter sweeps. A distinct diagnosis can justify revisiting a failure. A compiler repair gets a new build ID and retains the failed record.
4. Measure an ordinary request for each side at each length. Use the opposite order at 32K. Stop on output, score or work mismatch. If both lengths save at least 1%, begin a fresh full trial. If the weaker result is at least 0.15% and the stronger at least 0.75%, allow one order reversal. After that require four positive pairs and at least 0.5% median savings at each length. Otherwise defer. These are screening choices and can miss small gains.
5. Keep screen pairs outside qualification. Use five new alternating pairs per length against the original control, the unchanged [release checks](../validation/gguf/improvement_gate.py), independent models, diverse requests and seven forced rollback positions. A qualified build gets its own direct comparison against public GitHub. Never add percentage gains. Do not publish, enable a default or change precision as part of this loop.
6. After three unsuccessful ideas, refresh the profile and move to another bottleneck. Record what was ruled out, the cost and the next experiment. Preserve held work and report every two active hours on the MacBook and every two clock hours on the rental.

## First M5 Max pass

The first reference is `longGateLaunch`, the strongest verified build at setup. Its matched Qwen4-35B-A3B comparison with public `0e98f4b` saved 4.15% at 16K and 4.28% at 32K. This gain predates discovery. The newer `longRowsLaunch` saved 4.44% and 4.60% versus the original lab control but failed an independent coding time check. Keep it disabled.

The instrumented reference showed these milliseconds **per sampled 2,048-token prompt graph**. The profiler splits commands and adds overhead. Rows estimate exposure, without claiming any speedup.

| Work | 16K | 32K | First question |
|---|---:|---:|---|
| Routed expert products | 110.73 | 114.35 | Is a standalone weighting pass still present? |
| Attention | 110.67 | 108.88 | Can overlapping sparse key reads shorten the dependent chain? |
| Largest Q5 product | 60.73 | 60.26 | Can a producer remove input movement without a new copy? |
| Recurrent update | 50.20 | 50.06 | Can one reduction carry the current score and next projection? |
| Four-stream residual operation | 33.35 | 33.33 | Which downstream reads remain after existing RMS fusion? |
| Q6 gated projection | 24.95 | 24.88 | Can the result stay in registers through the mixing step? |

The [expert audit](../validation/gguf/build_down_audit.py) at 16K counted 40 compact down projections at 2,044 tokens and 280 at 2,048 tokens. Fused reductions had the same counts, with no standalone private multiply observed. This rules out the proposed separate multiply saving for the sampled path. The [live ledger](M5_MAX_TRIALS.md#short-experiments) records subsequent decisions.

Keep the original precision and fixed work for these tests. A separately proposed algorithm that changes the number of predictions needs its own quality and performance protocol. Muse Glimmer timing claims remain blocked pending exact score parity in the general optimized Metal library.

## Cross-query reuse to investigate

A [vLLM experiment](https://github.com/vllm-project/vllm/issues/55394) and [Sushi's sparse attention notes](https://github.com/beamivalice/sushi/blob/main/docs/qwen4-qsa-long-context.md) suggest reusing selected keys and values across neighboring queries. Measure consecutive rows on the same sequence first. Count matching live indices at the same positions in 32-key groups, ignoring the bias bits only when comparing addresses. Keep biases, accumulation order and output locations independent. Arbitrary overlap cannot predict how many exact groups match. Skip the fusion if matches are scarce. On the Max reprofile after the route check, attention consumed about 111 and 109 ms per sampled prompt graph at 16K and 32K. The separate attempt to reduce final exchange barriers cost 0.11% and 0.26% per request.

## Verification and dense follow-up

The 16K and 32K profiles taken after `scaleBroadcast` put the largest Q5_K prompt projection at 60.72 and 60.30 ms per sampled 2,048-token graph. The Q6 vocabulary head took about 1.12 ms per sampled four-token verification graph. Preserving FP32 bits when packing the Q6 input once per graph saved too little in the request test. `q6ByteDecode` passed the CPU byte test but changed the retained GPU score digest and was rejected at the first mismatch. The integer test establishes the mapping of the packed bytes only.

[Apple's TensorOps session](https://developer.apple.com/videos/play/wwdc2026/330/?time=484) describes custom dequantization into cooperative operands. The [MPP guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf#page=10) explains why the per-thread element assignment is device dependent. Before implementing a Q5_K register input, check source-operand support and the logical indices held by each lane using an untimed runtime probe. Preserve the four cooperating groups and paired reduction order. Drop the idea if duplicating the unpack across groups is necessary. The leased machine has no standalone Metal compiler in its selected developer tools. The locked worker's runtime compiler remains available for ordinary experiments.

### CPU embedding staging

[Splash's M5 Pro study](https://github.com/incoai/splash/pull/962) reports about 0.9 ms to stage 16 rows of per-layer embeddings and about 0.55 ms of work available for overlap. Its combined three changes reduced a 32K cycle from 31.52 to 30.69 ms. No isolated staging speedup was reported. MetalPort places per-layer embeddings on the CPU and b13044 already prefetches eligible rows. The four-token verifier needs its own measurement of CPU gather, outstanding independent GPU work and first dependent wait. Metal dispatch timings alone miss that gap. An extra queue is worthwhile only if the exposed wait is material.

The original mapOnce proof failed context creation before timings. A local Clang parser test reproduced an invalid unroll directive in both ticket loops. The separate mapTickets build corrects the directives and preserves the routing algorithm. Keep the error record separate.

### Coverage gate for adjacent sparse requests

The [CPU counter](../validation/gguf/sparse_reuse.py) measures identical address groups in disjoint adjacent query pairs within each sequence and layer. It includes unpaired rows in total work and ignores no-op groups at negative MAXHALF. Negative finite bias bits remain valid. Shifting a row by one key can yield 63 common addresses out of 64 and **zero** shareable groups. Five [synthetic tests](../tests/test_sparse_reuse.py) check the rules.

After mapOnce, attention accounted for 110.70 and 108.88 ms per instrumented 2,048-token prompt graph. Under an optimistic linear model allocating all this time to key/value traffic, a 1% whole-request saving requires avoiding about 13% of those reads at 16K and 10% at 32K. Actual costs include dot products, softmax and merge, and profiler overhead inflates the apparent time available. Use these estimates to drop low-coverage designs. The existing operation trace has no row data. Actual reuse is still unknown.

### Reduce the expert output workspace

[Kipp's published M5 Max benchmark](https://github.com/Polished-Snow/Kipp/blob/main/docs/BENCHMARKS.md) reports about 6% higher Qwen3-4B prefill throughput after combining shared weight decoding with smaller threadgroup storage. That result does not isolate the effect of occupancy. Our compact expert kernels already share dequantization. The opportunity is in their output stage.

At 16K the Max dispatch audit counted 320 compact gate/up products and 320 matching down products. The main loop needs 4 KiB of half-precision weights and 4 KiB of activations. The final 64 × 64 FP32 results occupy 16 KiB. Test draining two 32-row panels through the same 8 KiB, retaining all four accumulators and the original arithmetic. Require a uniform barrier between readers and the next writers. Keep full storage for every other launch. The second pass may cost more than improved occupancy saves. Screen once at both lengths and drop a weak result.

The [panelDrain screen](M5_MAX_TRIALS.md) passed output checks but cost 108 ms at 16K and saved only 22 ms at 32K. Prompt processing alone slowed by 157 ms and 1 ms respectively. Keep the original workspace. The paired requests do not establish whether extra barriers or longer accumulator lifetimes caused the loss.

### Short residuals and compact routing

The short stream injection fusion passed exact output checks but wall time increased by 12 and 91 ms at 16K and 32K. Generation saved 66 and 36 ms, offset by slower prompt processing. No dispatch counts were collected, so the individual contribution of this fusion remains uncertain. The repaired route ticket experiment compiled, passed both exact checks and saved 4 ms at 16K while costing 36 ms at 32K. Both ideas are deferred. The worker started a fresh profile at both lengths after the third miss.

### Four-token Q6 gates

The profile after mapTickets measured 1.305 and 1.327 ms per instrumented verification graph for the 256 × 8,192 Q6 projection. The prompt fusion requires much larger batches. The [short verifier proof](../validation/gguf/build_verify_gate_fold.py) shares activation loads across four streams and passes their gates directly to the ordered hidden-state mix. Each eligible 8,192 × 4 FP32 gate contains 128 KiB. A fused path can remove its write and subsequent read. It can also increase register pressure. The [CPU tests](../tests/test_verify_gate_fold.py) check addressing, preservation of the reduction code and the real graph matcher. An untimed run must count MP_VERIFY_GATE before attributing request savings to the fusion.

### Shared Q8 prompt projections

The [Q8 prompt proof](../validation/gguf/build_q8_prompt_glu.py) consumes two private FP32 results inside their SwiGLU tile. Two 512 × 2,048 matrices, each written and read once, account for 16 MiB of logical traffic per eligible pair. Actual DRAM traffic can be lower. The [matcher tests](../tests/test_q8_prompt_glu.py) include swapped producers, additional readers and output aliases. The 2,044-token tail intentionally falls back.

The mapTickets profile shows 12.41 / 12.23 ms for all Q8_0 2,048 × 512 products plus 0.69 / 0.67 ms for all SwiGLU calls per sampled block. Seven or fifteen full blocks give about 92 / 194 ms of exposure. Even removing all that work would be under 1% at 16K. Treat a larger isolated result cautiously. Count MP_Q8_PROMPT_GLU in an untimed run before crediting savings. Do not sweep tile sizes on a weak result.

### Matching CPU work and verifier coverage

The [fusion bit set](../validation/gguf/build_fusion_bits.py) checks every registered operation sequence in parallel. It visits complete matches in their original order and keeps the original structural, ownership, alias and numerical checks. The [CPU test](../tests/test_fusion_bits.py) compares 28,672 combinations of operation sequence and length, including the high bit and matching prefixes. Real execution cost depends on how much host work overlaps the GPU.

[TurboSpark's recurrent tape study](https://github.com/whit3rabbit/turbospark/blob/main/docs/KAPITSA_KERNELS.md#item-1-the-lazy-rank-1-gdn-verify-tape) reports gains from replaying stored coefficients. Our verifier already avoids large restores. The entire recurrent update accounts for an estimated 0.73% and 0.55% of request time from mapTickets profile shares. Reconsider only if the change also eliminates a measured copy. The draft commit timing belongs to another stage.

### Command boundary calculation

[boundaryProof](../validation/gguf/build_boundary_proof.py) leaves the first projection trigger alone. A fusion can advance the graph walk by at most 16 nodes. When planning a 256-node command, the walk must enter the last 32 nodes through one of the first 16 positions of that suffix. Work backwards from the end to compute the exit for each possible entry. If all exits agree, the prefix cannot change where the command ends. Otherwise run the original walk. For the final chunk the endpoint is already known. A [compiled CPU test](../tests/test_boundary_proof.py) compared 20,000 generated walks, including ambiguous cases and the maximum stride.

The separate cached pipeline lookup cost 0.47% / 0.11% per request and precomputing expert activation corrections in SwiGLU cost 0.84% / 0.59%. Both passed output checks and were deferred. The Q5 packed-word prefetch changed retained scores and failed the first exact comparison.

### Execution and stream history

The boundary calculation preserved correctness but saved no time (−0.01% / −0.36%). Updating only Metal offsets on repeated bindings also had no measurable benefit (−0.09% / +0.00%). A separate [last writer index](../validation/gguf/build_last_writer.py) checks source reads only against earlier writes, with the same overlap predicate. Destination writes retain complete scans. A compiled comparison against a linear hazard check covered 60,000 operations across resets.

The prompt history trial was mixed (−0.38% / +0.23%). The 2,051 × 8,192 profiler label already includes the fused convolution, so counting it as an additional copy would overestimate the savings. No independent evidence of an eliminated dispatch yet.
