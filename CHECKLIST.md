# MetalPort compatibility checklist

This checklist covers PyTorch and CUDA compatibility as tested with the 0.33 development build. Version 0.34.0b1 adds the engine for GGUF models, which has [its own checklist](docs/NATIVE_ENGINE.md#engineering-checklist). Covered here are the [attention and generation tests](validation/round126/README.md), [model transfer checks](benchmarks/transfer/README.md), [competitor comparisons](benchmarks/comparison/README.md) and the [compiler benchmark](benchmarks/compatibility/README.md). The [25-script baseline](PERFORMANCE.md#cuda-extensions-and-block-fp8) measures selected examples. Passing one script does not certify a package, a compiler or a hardware feature.

**24 of 33 scoped milestones verified.** Seven are partial and two are blocked. U10 and U14 require the [tested opt-in build](COMPATIBILITY.md#native-queues-and-allocator). [All 12 model groups](#model-validation-queue) have a scoped end-to-end pass, including two native Apple backends. A checked row covers only the stated behavior and linked inputs. It does not certify the entire library.

## Apple M2 and RTX 4070 Laptop GPU

[Run details and reproduction](benchmarks/field/two_devices/M2.md) · [Machine-readable summary](evidence/field/two_devices/m2-4070.json)

Both M2 builds passed **400/400** compatibility cases and **4,672/4,672** comparisons with fresh 4070 results. The latter repeat 1,168 existing workloads through four interfaces. The partial and blocked counts are unchanged. The [51-task plan](COMPATIBILITY_PLAN.md#what-remains-after-the-rtx-4070-tests) has four open checks.

| Area | Verified scope | Remaining gap |
| --- | --- | --- |
| U01, U03, U17 | CUDA source, generated wrappers, PTX and SM89 binary replay. Added packed dot products and absolute differences. | General project builds, linking, instruction and driver coverage |
| U02, U07 | 84 attention cases and 30 more with retained reduction dimensions | Arbitrary JIT and fused attention |
| U04 | 26 checks on explicitly edited sources. Original panel stays at 199/200. | Correct upstream source or an authoritative solver specification |
| U11, U12 | 57 byte-exact source replays with a bounded cache for changing batches and input buffers | General graph capture and opaque plan import |
| U15 | 134 successful calls and seven expected failures per mixed-precision run | M2 and M5 together, two NVIDIA GPUs with NCCL, then comparison of both pairs |

The full M2 suite on PyTorch 2.14.0 passed 1,522 tests with five skips. On 2.9.1 it passed 1,510 with 16 skips and one eager MPS parity failure. The [grouped convolution diagnostic](benchmarks/field/two_devices/M2.md#regression-results) matched native CUDA graphs and CPU FP64 on all 78 replays per build. All 27 focused tests passed again on each final build.

## Latest results on Apple M5 and RTX 4070 Laptop GPU

**[Overnight validation](evidence/field/overnight-1221.json)** · All 48,000 additional M5–4070 comparisons stayed within tolerance across six input sets, four routes and two PyTorch builds on the same 1,000 kernels. Five input and kernel combinations exceeded the FP64 threshold on both GPUs. All 15 architecture and format replays passed.

**[47/47 tasks possible with the available inputs and hardware](COMPATIBILITY_PLAN.md#what-remains-after-the-rtx-4070-tests)** · 47/51 overall. One task needs upstream clarification. Three need independent same-family GPU pairs. These counts include diagnostic work. The [inference roadmap](docs/INFERENCE_PLAN.md) is a separate proposal.

**[184/184 new paired cases](benchmarks/field/compiler_pair/README.md)** · 46 upstream kernel entries, four inputs each. Both PyTorch builds on one M5 matched the RTX 4070 Laptop GPU and CPU references. Maximum absolute M5–CUDA difference was 4.77 × 10⁻⁷. This is a correctness comparison.

| Area | Verified on each M5 build | Remaining limit |
| --- | --- | --- |
| U02 · Triton | 68/68 using MPS tensor blocks, including in-place SwiGLU gradients. Native Metal now passes the same 68/68 via LLVM, including all eight four-warp cases. | Arbitrary JIT functions, synchronization, tuning policies and target-specific operations |
| U01 · CUDA C++ | 116/116 from llm.c, including forward and backward kernels, cooperative group ranks and bias reductions | General CUDA language support, device linking and external SDKs |

**[Attention, graph replay and two-rank tests](benchmarks/field/two_devices/README.md)** · Results per PyTorch build on the same M5, with implicit MPS fallback disabled.

| Area | Checked against the RTX 4070 | Remaining limit |
| --- | --- | --- |
| U02 and U07 · Triton and attention | 84/84, including 36 rectangular and 24 streaming cases | Tensor operations on MPS. Arbitrary fused programs remain open. |
| U04 · CuPy | 26/26 on two explicitly edited sources | Original builds remain 199/200. Both upstream revisions are unchanged. |
| U11 and U12 · Replay | 57/57 byte-identical outputs across static, dynamic and plugin cases | The Mac requires ONNX and reviewed plugin source. Opaque plans remain blocked. |
| U15 · Communication | 54 successful calls and 7 expected failures on physical M5 and RTX ranks | Host staging. The separate M5 loopback covers one physical GPU. Two GPUs of each family are still needed for the comparison. |

**[1,000 new CUDA kernels and 168 held-out cases](benchmarks/field/thousand/README.md)** · Both M5 builds matched the RTX 4070 and CPU reference on every main and held-out case. The same workloads ran through two original NVIDIA formats and two generated C++ interfaces.

| Area | New coverage per Mac build | Still open |
| --- | --- | --- |
| U17 · CUDA binaries | 0 to 1,000/1,000 each for standalone PTX and SM89 cubins | Wider instruction coverage, device linking and driver behavior |
| U03 · Extensions | 1,000/1,000 generated PyTorch tensor wrappers | Arbitrary project builds, host objects and external libraries |
| U01 · CUDA C++ | 1,000/1,000 generated device functions | General control flow, synchronization and device libraries |

A second input run included negative values in 980 cases. Both GPUs agreed on 1,000/1,000 per interface and passed **998/1,000** against FP64. [Two numerical exceptions](benchmarks/field/thousand/README.md#second-input-check) remain visible. The sample covers FP32 pointwise workloads. All three parent areas remain partial.

**[47 of 51 tasks checked](COMPATIBILITY_PLAN.md)** · [The RTX 4070 tests](benchmarks/field/rtx/README.md) added 14 checks. Four remain open. CuPy needs corrected sources and the NCCL comparison needs two NVIDIA GPUs and two Apple GPUs.

- **U11.7** · All 48 replay snapshots matched. Three-stream traces confirmed event order and exposed a CUDA pool recapture failure without a surviving owner.
- **U16** · The M5 and 4070 ran a complete small sharded decoder. Tokens, expert choices and cache snapshots matched the reference. Six worker exits were detected and recovered across two runs. The M5 alone was faster.
- **U01–U04, U07 and U17** · New translation covers partial-warp barriers, block compare-exchange, FP32 math, Triton byte permutation and an SM89 trap. Both M5 builds passed 96 torchsort and 12 FlashAttention comparisons each. All **12,090 matched calls** passed across 400 distinct kernels in 15 target and format combinations on driver 610.74.

- [**U07.6, U03.5 and U02.1**](benchmarks/field/gaps/README.md) · Both builds passed 16 attention comparisons, 48 native-library comparisons and nine live versus frozen transpose checks each. Five additional recurrent attention calls passed. A sixth made an unsafe partial read and was rejected. Triton block execution is opt-in.
- **U11** · Three BF16 decoders processed four equal-length rows in one graph call, with exact scores and live caches. Two Qwen3 models stayed serial after the grouped prototype changed results. Two unequal prefixes can share one graph replay. Sliding-window decoder checks passed all 136 steps. [Native conditional replay](benchmarks/field/GRAPH_LIFETIME.md) matched straight-line capture for 160 of 160 pretrained layer outputs across five checkpoints. All 48 three-queue snapshots passed through reset and recapture. CUDA comparison is pending.
- **U07** · All 280 conditional full-fusion replays passed. Forced FP32 Pythia matched all 8,820 choices on two builds with exact logits and caches.
- **U03, U02 and U17** · 192 torchsort comparisons passed across both builds. Three upstream packages passed targeted inference checks. Batch copy and compute overlapped in all eight staged trials. Both SM89 entry points passed 32 checks across two image formats. Valid inputs now cover [148 of 259 device-function returns](benchmarks/field/RETURN_PANEL.md). [U17.2 passed under the documented caller bounds](benchmarks/field/RETURN_PANEL.md#which-guards-can-fire). The other 111 sites remain diagnostic-only and were ruled out for those callers.

- [**U11 · Padded prompts and mixed lengths**](benchmarks/field/MIXED_REPLAY.md) · **9,408/9,408** new score vectors matched independent unpadded inference on 12 checkpoints, two precisions and two PyTorch builds. A missed FP32 attention transition initially changed 80 vectors on LLM-jp. All 24 FP32 configurations were retested after the fix. That baseline uses serial replay.
- [**U11 · Graph capture and rollback**](benchmarks/field/MIXED_REPLAY.md#guarded-callable-capture) · **120/120** changed-input calls matched eager inference on 15 backbones. All 120 injected late failures restored both stages. Two-queue gated MLP replay passed 768 comparisons on the verified 2.14 build.

- [**U11 · BF16 cache accuracy**](benchmarks/field/BF16_REPLAY.md) · **12/12** previously failing configurations passed. Greedy mismatches fell from **304 to zero** on the original prefixes. Every vocabulary score matched uncached BF16 inference at **13,968/13,968** decisions, both on those histories and in a separate free-generation run. **6,688/6,912** batch appends used one-token replay. The other 224 rebuilt the prefix.
- [**U11 · Incremental decoder accuracy**](benchmarks/field/CAUSAL_REPLAY.md) · The opt-in FP32 decoder passed **64/64** runs, up from **23/64** with ordinary caching. All **6,208** next-token score vectors had zero measured FP32 relative L2 error against the full-prefix reference on Pythia 410M and DistilGPT2. **5,856/6,144** appends used one-token replay. The other 288 rebuilt the prefix. These operations can increase latency.
- [**U11 · Additional prompts and longer sequences**](benchmarks/field/CAUSAL_REPLAY.md#four-additional-prompts) · **104/104** runs on four more prompts passed across seven checkpoints. All **16/16** runs extending two original prompts to 256 steps passed.
- [**U01–U04 and U17**](benchmarks/field/ATOMIC_REPLAY.md#cuda-ptx-and-triton-atomics) · **45/45** masked Triton exports and **143/143** additional CUDA binaries per build passed on Metal. The binaries cover 13 atomic programs on 11 targets. Reading an old 64-bit value can require a bounded ordered launch.
- [**U07 and U11**](benchmarks/field/ATOMIC_REPLAY.md) · **36,864/36,864** CPU FP32 Gaussian cases passed with the optional ARM mode. Explicit SDPA fusion passed **280/280** conditional replays across seven pretrained encoders. The 12 ViT misses in that run are resolved in the newer panel above. The earlier report retains the original cached and full-prefix controls.
- [**U17**](benchmarks/field/ARCHITECTURES.md) · Both builds ran **400/400** fixed kernels on **11 targets** from standalone cubins and machine-only fatbins. The ordered-grid fix reduced failures from **71 to 0** on 98,304 repeated checks.
- [**U01, U02, U03 and U04**](benchmarks/field/TRANSFERS.md) · CUDA counters, C++ wrappers and CuPy calls passed the new checks. **36 additional Triton exports** ran with checked shared-memory copies. Copy overlap remains unverified. The original CuPy panel stays at [199/200](benchmarks/cupy/RESTORED.md) because one CUDA source is incomplete.
- [**U07 and U11**](benchmarks/field/ATTENTION_REPLAY.md) · **65,536/65,536** streaming derivative cases passed. [Growing-cache replay](benchmarks/field/ATTENTION_REPLAY.md#growing-cache-on-the-installed-wheel) matched **57,456/57,456** eager steps on seven models. Six of 28 shorter configurations with the original cache missed the uncached logit limit. The default Gaussian calculation differs from CPU FP32 in eight original cases and passes the double-precision control. [Packed projections](benchmarks/field/CACHE_LAYOUTS.md) reproduced 24,576 generated tokens on Qwen2.5, Qwen3 and Gemma 3.
- [**U12**](benchmarks/field/INTERCHANGE_VIDEO.md) · **10/10 pretrained ONNX exports** passed on seeded image and video inputs. Three TensorRT engines now have reference results. Only their source paths run here.
- [**U15 and U16**](benchmarks/field/TRANSFERS.md#local-gloo-ranks) · **233,472** local Gloo collectives and **72** recovery checks passed. A separate physical pair passed 200 host-staged operations. Multi-GPU NCCL remains unverified.

### Earlier field checks

- [U17-B passed on M5](benchmarks/field/SM89_FINAL.md). Both PyTorch builds ran **400/400** standalone SM89 cubins and **400/400** machine-only fatbins. All 78 images with internal functions passed. A separate timestep stress test still shows [rounding differences](benchmarks/field/SM89_FINAL.md#timestep-precision).
- [SM89 storage and control flow](benchmarks/field/SM89_STORAGE.md) previously added 91 kernels and brought the same panel to 394/400. Targeted inputs reached all eight newly tested return sites.
- [The previous 22 kernels with device functions](benchmarks/field/SM89_HELPERS.md) passed on both builds. The same changes enabled four other kernels, bringing U17 to **303 of 400** on the M5. All 277 previous passes were retained.
- [Device functions and conditional execution](benchmarks/field/SM89_CALLS.md) raised U17 machine-code coverage from 201 to **277 of 400** on both PyTorch builds. The 76 additions include 36 kernels containing internal functions. All 201 earlier passes were retained.
- [Nested and unrolled loops](benchmarks/field/BINARY.md#nested-and-unrolled-loops) raised U17 machine-code coverage from 183 to **201 of 400** on both builds. All 18 additions came from the 82 branch and loop failures. The M5 matched CPU references exactly in 200 additional stress cases per build.
- [The previous 200 U17 validation rounds](benchmarks/field/SM89.md) raised machine-code coverage from 127 to **183 of 400** on both builds. All 117 kernels with the shared loader failure now load. Of those, 16 run on Metal and 101 still fail translation.
- [200 new compatibility cases](benchmarks/field/COMPACT.md) went from 0 to **200 passes** on both PyTorch builds. The SM89 translator retained all 72 previous passes and added 55. U07, U11 and U17 remain partial.
- [DeepSeek-V3 generation](benchmarks/field/STREAMING.md) completes **P15**. Both local ranks generated two tokens through all 61 layers of the original 671B model. Four more pretrained Mamba checkpoints matched their resident runs exactly.
- [Indexed replay and compiler tests](benchmarks/field/INDEXED.md) took **50 more selected cases from rejection to passing** on both PyTorch builds. The M5 matched all logits and pooled probabilities across 12 additional pretrained classifiers. Four checkpoints were reserved until after the fixes. U01, U04, U07 and U11 gained coverage and remain partial.
- [50 compatibility rounds](benchmarks/field/BRIDGES.md) moved **50 rejected operations to 50 passes** on both PyTorch builds with two seeds. The changes cover 20 CUDA math calls through U01 and U04, 12 U07 score functions with second derivatives and 18 U11 state updates with rollback. The broader milestones remain partial.
- [Q5 and sparse attention](docs/QWEN4_JOINT.md) preserved all 16 Qwen responses. The candidate measured 888 prompt tokens/s at 16K and 887 at 32K. The per-length results moved in opposite directions, so the experiment remains opt-in.
- [New compatibility checks](benchmarks/field/CONTINUITY.md) cover second derivatives through learned attention tables, seeded replay, transactional state updates, rooted collectives and CUDA binaries.
- [Encoder interchange](benchmarks/field/CONTINUITY.md#encoder-interchange) passed on **29 pretrained encoders** against both CPU PyTorch and ONNX Runtime. This covers exported vision, text and speech graphs. Direct TensorRT engine execution remains blocked.
- [Local sharding](benchmarks/field/CONTINUITY.md#local-sharding) passed **1,728/1,728** prompt batches with each of two optional projection policies on a reduced DeepSeek-V3. The full V3 run is above. Independent GPUs remain untested.
- [Automatic attention](benchmarks/field/CONTINUITY.md#cached-generation) preserved every cached logit and token choice in **22,540 replays** across 12 pretrained decoders. [Hybrid decoding](benchmarks/field/CONTINUITY.md#mixed-convolution-and-attention) matched all **4,800** LFM2 choices with active cache lengths. These results apply to the specified cache and attention policies.
- [Mamba2-130M](benchmarks/field/CONTINUITY.md#state-space-models) ran the original generation CLI on both builds and matched **13,520/13,520** choices in the streaming comparison. Direct convolution imports now work for the tested API subset.
- [Packed Mamba2](benchmarks/field/CONTINUITY.md#packed-state) matched **66,559/66,560** choices in the first panel. The single mismatch reproduced on PyTorch 2.14.0. The installed wheel matched all **30,960** choices on a separate 128-step panel.
- [Cached generation and trainable attention](benchmarks/field/DECODE.md) matched **31,800/31,800 token choices** across 12 pretrained decoders. Of 114 configurations, 109 passed all numerical checks. Full fusion missed three tolerances and cached vs uncached evaluation missed two. Three other pretrained checkpoints passed 3,248 attention layer checks with learned biases.
- [Returned attention maps and cache updates](benchmarks/field/VISIBLE.md) passed another 50 cases on both PyTorch builds, including 80 replays across eight new pretrained checkpoints. All 120 invalid cache reads left the caller's buffers unchanged.
- [Dynamic routing and attention](benchmarks/field/ROUTED.md) passed 50/50 selected cases per PyTorch build. Seven new pretrained backbones plus a retrieval head matched all selected IDs in 70 replays. The isolated top-k stage ran 1.20–1.42× faster with fusion on M5.
- The [three-expert review and 50 follow-up cases](benchmarks/field/REVIEW.md) resolved 50 targeted failures across eight partial items on both tested PyTorch builds. Seven pretrained classifiers now replay top-five ranking and gather exactly. The [remaining work](benchmarks/field/REVIEW.md#what-could-unblock-the-remaining-work) still includes the full DeepSeek checkpoint and hardware-specific tests.
- Partial implementations cover U01–U04, U07, U11 and U17. [Dynamic replay and attention fusion](benchmarks/field/DYNAMIC.md) passed on ten additional checkpoints on Apple M5. The open C milestones include arbitrary GPU commands and arbitrary fused kernels.
- [MiniMax H3 text-to-video with stereo audio](benchmarks/h3/README.md#apple-m5-results) passed end to end as a specialized runner. The M5 produced 124 frames at 864×480 in a median of 355.00 s versus 370.42 s previously, with identical video and audio in all four pairs. All 800 large 4-bit projections and [200 dense attention calls](benchmarks/h3/README.md#tiled-attention-and-decoder-results) used the optimized paths. [FastWan and Qwen operator checks](benchmarks/h3/README.md#4-bit-projection-results) passed. Compiler milestones are unchanged.
- U12 needs direct plan execution. U15 needs both hardware pairs. [U17](benchmarks/field/rtx/README.md#cupy-and-binary-execution) still has instruction, module and driver limits. [Model prerequisites](#remaining-model-prerequisites) are tracked separately.
- The [round 123 validation](validation/round123/README.md) runs 13 inputs that the v0.20 compiler rejected across all five open software items. CUDA execution and independent GPUs remain unavailable on this host.

## Latest U07 and U11 checks

- [x] **U11** · [Mix prompt lengths, pause rows and reuse finished slots](benchmarks/field/MIXED_REPLAY.md#try-mixed-lengths) in FP32 and BF16. All 1,248 lifecycle comparisons and 2,496 longer-context row results matched the reference.

- [x] **U07** · [Select ARM rounding for erf tails](benchmarks/field/ATOMIC_REPLAY.md#gaussian-peak-gradients) when matching CPU FP32 peak derivatives. The more accurate default remains available for double-precision references.
- [x] **U11** · [Guard nested reads and variable embedding sizes](benchmarks/field/ATOMIC_REPLAY.md#choosing-an-attention-mode) without touching skipped branches. A failed read rolls back supported state updates.
- [x] **U11** · [Meet the uncached FP32 logit limit](benchmarks/field/CAUSAL_REPLAY.md#measurement-protocol) over the original eight prompts on both builds and both attention backends, using real incremental steps and the unchanged 5 × 10⁻⁵ threshold.
- [x] **U07** · Resolved the [12 full-fusion ViT misses](benchmarks/field/LOCAL30.md) across both input sets and builds.

- [x] **U07** · [100 composed score cases](benchmarks/field/COMPACT.md#attention) passed output, gradient and second derivative checks on two builds and two seeds.
- [x] **U11** · [100 dynamic state cases](benchmarks/field/COMPACT.md#replay) passed 3,200 valid replays and restored both buffers on 3,200 injected failures across the same builds and seeds.
- [x] **U11** · [Automatic attention on Pythia](benchmarks/field/COMPACT.md#pythia) matched 1,470/1,470 eager token choices and 784/784 cached steps. The two original forced-fusion misses are [resolved](benchmarks/field/CLOSE6.md).

- [x] **U07** · Compile [16 integer and Boolean masks](benchmarks/field/INDEXED.md#boundaries-and-evidence) against FP64 attention references on two seeds and both PyTorch builds.
- [x] **U11** · Replay [12 additional pretrained classifiers](benchmarks/field/INDEXED.md#pretrained-models) at three batch sizes with grouped reductions. All 36 injected late failures per build restored both state buffers.

- [x] **U07** · Differentiate indexed score tables and the maximum score. All [464 pretrained checks with a maximum-score term](benchmarks/field/DECODE.md#maximum-score-gradients) passed. The higher-precision trigonometric control passed 240/240 held-out cases per build.
- [x] **U07** · Compiled Hessian-vector products through indexed score tables passed 928 pretrained checks across the two builds.
- [x] **U07** · The optional [native score backend](benchmarks/field/CONTINUITY.md#attention-gradient-controls) passed **42,688/42,688** pretrained layer checks. A separate test compensating every dot product missed seven peak-gradient checks. Near ties still affect which score receives the gradient.
- [x] **U07** · [Streaming and native gradient checks](benchmarks/field/CONTINUITY.md#long-attention-gradients) both passed at lengths up to 1,182 tokens in two T5 encoders. Native scores require extra memory.
- [ ] **U07** · CPU FP32 trigonometric functions picked different winners in 38 of those 240 cases per build. Arbitrary fused kernels, derivatives beyond the supported second-order graphs and differentiable discrete routing remain open.
- [x] **U11** · Reuse index bounds checks and preserve cache state across invalid writes. [Journaled replay](benchmarks/field/DECODE.md#dynamic-caches) covers overlapping, scattered and advanced integer writes through supported views. [All 9,600 invalid attempts](evidence/field/views.json) preserved the original cache and all 9,600 valid retries matched eager MPS.
- [x] **U11** · Across both builds, 96,000 injected failures restored cache contents exactly and 96,000 valid retries matched eager execution. This includes writes through stepped slices, reshaped views and overlapping axes.
- [x] **U11** · [Indexed accumulation](benchmarks/field/CONTINUITY.md#indexed-accumulation) recovered both buffers on **1,344** failed replays. [BART and T5](benchmarks/field/CONTINUITY.md#encoder-and-decoder-caches) matched eager cached execution on **18,432** replays. Recomputing the full prefix in BF16 changed 38 choices out of 9,216 for each cache policy, including in eager PyTorch.
- [x] **U11** · The [installed wheel](benchmarks/field/CONTINUITY.md#installed-wheel) matched Transformers on **96/96** T5 generations. A longer LFM2 run matched **9,312/9,312** choices. The [automatic attention controls](benchmarks/field/CONTINUITY.md#what-went-wrong-with-full-fusion) recovered all 19 full-fusion misses against eager cached inference.
- [x] **U11** · [BF16 decoder replay](benchmarks/field/BF16_REPLAY.md#additional-inputs) handles unpadded, equal-length batches of one to three. All 96 text trials, 72 boundary trials, 2,880 per-prefix cache comparisons and 36 failure recovery tests passed on the M5.
- [ ] **U11** · General ragged batching, arbitrary mask layouts and general GPU capture remain open.
- [ ] **U11** · General GPU command capture, cross-stream and concurrent RNG behavior and unrestricted mutable views remain open. Dynamic inference still uses PyTorch dispatch and host checks.

<a id="seven-partial-items"></a>

## Partial items

Each row has three milestones. **A** covers the working core. **B** is a larger, reproducible test on one Mac. **C** describes the final capability. **19 of 27 subitems passed** across the original nine rows. P15 and U16 passed all three. The seven remaining partial rows have passed 13 of their 21 milestones. The original denominator stays at 33. The U11 and U07 checks below are parts of C and add no points to A or B.

| Item | A · Core | B · Extended test | C · Final milestone |
| --- | --- | --- | --- |
| P15 · DeepSeek-V3 | ✓ Reduced model and real layer | ✓ 20 prompt batches on two local ranks plus [larger runs](benchmarks/field/README.md#local-ranks) | ✓ [Pretrained 671B generation](benchmarks/field/STREAMING.md) |
| U01 · CUDA C++ | ✓ Reviewed kernels | ✓ 200/200 Metal builds plus [200 new numerical passes](benchmarks/field/README.md#cuda-panels) | General CUDA toolchain |
| U02 · Triton | ✓ Reference suite | ✓ 200/200 pointwise exports plus [324 reductions](benchmarks/field/README.md#triton-reductions) | General JIT and target-specific code |
| U03 · Extensions | ✓ Reviewed bindings | ✓ [200/200 wrappers executed](benchmarks/field/README.md#extensions) | Arbitrary C++ builds and libraries |
| U04 · CuPy | ✓ Inference kernels | [**199/200** with caller inputs](benchmarks/cupy/RESTORED.md) · 192/200 literal builds · 20/20 classifiers per placement | NVIDIA runtime and general binary support |
| U07 · Attention | ✓ Reviewed layouts | ✓ 200/200 numerical cases plus [gradient checks](benchmarks/field/README.md#attention) | [Top-k routing](benchmarks/field/ROUTED.md) and [learned score gradients](benchmarks/field/DECODE.md#learned-attention-scores) · Arbitrary fused kernels remain open |
| U11 · Graphs | ✓ Fixed buffers and state | ✓ [Native replay with Qwen2.5 and Qwen3 weights](benchmarks/field/REPLAY.md) | [Mixed lengths and guarded callables](benchmarks/field/MIXED_REPLAY.md), [dynamic replay](benchmarks/field/DYNAMIC.md), [guarded routing](benchmarks/field/ROUTED.md) and [cache rollback](benchmarks/field/DECODE.md#dynamic-caches) · General GPU capture remains open |
| U16 · Sharding | ✓ Local partitions | ✓ 200 collectives and peer recovery plus [token exchange](benchmarks/field/README.md#local-ranks) | ✓ [Two physical GPUs with peer recovery](benchmarks/field/rtx/README.md#physical-sharding) |
| U17 · CUDA binaries | ✓ [400/400 embedded PTX](benchmarks/field/BINARY.md) | ✓ [400/400 in both layouts on 11 targets](benchmarks/field/ARCHITECTURES.md) | [NVIDIA comparison](benchmarks/field/rtx/README.md#cupy-and-binary-execution) complete for the panel. Wider module, instruction and driver coverage remains open. |

[CuPy caller profiles and remaining failures](benchmarks/cupy/RESTORED.md) · [Previous extended benchmark](benchmarks/frontier/NEXT.md) · [CuPy selection and failures](benchmarks/cupy/README.md)

### 50 compatibility fixes across six areas

[All 50 previously failing checks passed on both PyTorch builds](benchmarks/field/PORTFOLIO.md). The fixes cover U11 graph replay, U04 CuPy, U07 attention, U01 CUDA math, U17 PTX and P09 FP8. Seven pretrained vision models went from rejected captures to **42 exact replays** across two builds. The tests use fixed shapes. General graph capture, arbitrary fused kernels and broader NVIDIA machine-code support remain open. The [case ledger](evidence/field/portfolio.json) lists the starting failure and result for each round.

### CUDA binaries on M5

[50 rounds on 400 kernels](benchmarks/field/BINARY.md) covered eight different kernels per round. Each kernel passed in all three containers with embedded PTX and [both machine-code layouts](benchmarks/field/SM89_FINAL.md). Each build ran 4,030 numerical launches and 4,635 short-buffer checks. Fifty separate synthetic probes tested changes to instructions and argument layouts.

### Textual PTX on M5

The [CuPy PTX loader](benchmarks/field/PTX.md) passed **400 of 400** NVIDIA-generated assembly files, up from 240. On the same 128 seeds, 51,584 numerical launches passed and all 930 truncated-output tests preserved storage. One color conversion matched NVIDIA's fused instruction order exactly. Five output bytes differed by one level from the earlier unfused CPU calculation. The [source and wheel suites](evidence/ptx/full-validation.json) each passed 780 tests. U04-B uses a separate panel. U17 still needs wider machine-code coverage. See the [driver comparison](benchmarks/field/rtx/README.md#cupy-and-binary-execution).

### Fresh CUDA tests on M5

The [field report](benchmarks/field/README.md) tracks the original targets separately from new tests. The published build compiled **177 of 200** previously unseen CUDA kernels. The updated compiler built all 200 and matched CPU references for each kernel through both direct launches and the CuPy adapter. On a separate 200-kernel reserve panel, 192 built before reserve-specific debugging and all 200 passed after fixes. These are controlled kernel tests on one physical M5.

The [single-column regression](benchmarks/field/README.md#single-column-regression) appeared only in a larger CuPy run. The [longer replay](benchmarks/field/README.md#longer-runs) cleared all 34 rejections and passed 967,200 launches through CuPy. The updated compiler passed 20,145 exact output checks and 6,644 guard checks for that kernel. The final [source and wheel checks](evidence/field/fix.json) passed 768 unit tests each. These are repeated inputs and tests of software behavior. They do not increase the number of models.

U03 now has output checks across every wrapper in its fixed 200-entry panel. Some kernels differ from the corresponding PyTorch operations on particular shapes. The [limits and negative tests](benchmarks/field/README.md#extensions) explain where source behavior matters. U04-B still uses its original 200 entries. Number 5 contains incomplete device code and also fails in NVIDIA’s compiler. The two experimental source edits are scored separately.

### Rounds 204–233 on M5

[All 30 rounds](validation/round204/README.md) · [Prior wheel](evidence/round204/before.json) · [Replays](evidence/round204/replay.json) · [Seed ledger](evidence/round204/rounds.json) · [Final suite](evidence/round204/compatibility.json)

- [x] **U04** · Verify 12 SpikingJelly neuron configurations, then run eight complete network configurations across five architectures. Check spikes, membrane voltages and output votes in source and dynamic placement.
- [x] **U03** · Exercise four DirectVoxGO extensions through their upstream loaders. Check three Adam variants, dense and sparse total variation, ray masks and four density conversion exports.
- [x] **U03** · [Replace tensor and scalar fields together](tests/test_round204.py) on a session-owned object. Reject malformed updates before changing any field.
- [ ] **U03 and U04** · General C++ object lifetimes, build scripts and external libraries remain open. The later [RTX 4070 comparison](benchmarks/field/rtx/README.md#cupy-and-binary-execution) covers borrowed streams, pointer attributes and selected NVIDIA executions.

### Rounds 174–203 on M5

[30-round checklist](validation/round174/README.md) · [Prior wheel](evidence/round174/before.json) · [Replay](evidence/round174/replay.json) · [Seed ledger](evidence/round174/rounds.json) · [Final compiler suite](evidence/round174/compatibility.json)

Each seed passed 400/400 fixed cases. The separate model and interop checks cover 26 CuPy rounds and four extension rounds. **29 passed completely and one has a known discrepancy.** U03 and U04 remain partial.

- [x] **U04** · Cross local CuPy module boundaries. Match CPU controls for six SAN operators and their explicit gradients. Preserve the top five classes in both seeded SAN-10 classifiers.
- [x] **U04** · Verify all four stages of seeded RedNet-26 and RedNet-50. These backbones also worked on the prior wheel.
- [x] **U04** · Borrow session-owned queues and verify event ordering across two native queues. Test dense Metal DLPack producers, offset storage, dynamic shared memory and optional buffers.
- [x] **U03** · Compile all four Swin window operations from unedited source. Verify square window grids in FP16 and FP32.
- [ ] **U03** · The unedited rectangular Swin merge reproduces the upstream kernel's address calculation and disagrees with the mathematical reference. [Reproducer and limits](validation/round174/README.md#swin-window-merge).

### Rounds 144–173 on M5

[30-round checklist](validation/round144/README.md) · [Replay](evidence/round144/replay.json) · [Seeded runs](evidence/round144/rounds.json) · [Final compiler suite](evidence/round144/compatibility.json)

Every round passed the 400 fixed cases with fresh input values. The additional checks below ran with source and dynamic placement. Nineteen focused on U03. Broader support remains partial for all five.

- [x] **U03** · Run PV-CNN’s 12 exports, BEVDepth pooling, TorchSparse half scatter, PoinTr grids and Stable DreamFusion’s optional derivatives. Exercise immutable pybind objects in a controlled fixture.
- [x] **U01** · Select shared or global memory for a checked load and accumulate FP16 values in global memory.
- [x] **U02** · Run Liger KL and total variation kernels with literal constants, default arguments, masked labels and padding.
- [x] **U04** · Verify contended FP16 additions, old values and rollback on six CuPy buffer sizes.
- [x] **U07** · Match 328 of 328 eager MPS token choices across four small cached decoders per placement.

### Rounds 139–143 on M5

[Five new rounds](validation/round139/README.md) passed all 400 fixed cases per seed with implicit MPS fallback disabled. The same cases recur with different values. The scoped wins below extend coverage. The seven partial milestones and four blocked milestones remain open.

- [x] **U03** · Load single-file Swish and Mish extensions, the torch-ngp frequency encoder and five TorchSparse CUDA functions from a mixed pybind backend.
- [x] **U01** · Run Vision-RWKV's shared-memory operator and pack large kernel argument lists. The newer backward passes. Its forward still rejects a divergent shuffle. The [gradient comparison](validation/round139/README.md) separates the published formula from the derivative of the forward implementation.
- [x] **U02** · Run three Liger backward kernels with two in-place outputs and verify untouched padding.
- [x] **U04** · Run the 7.61M-parameter M2M-PWC interpolator end to end with seeded weights. Both frames agreed with the CPU operator control within 0.000007.
- [x] **U07** · Match eager MPS on all 246 next-token choices across small OLMo 2, Granite and Phi-3 configurations per placement.

[Full replay](evidence/round139/replay.json) · [Regression tests](evidence/round139/validation.json) · [Compiler suite](evidence/round139/compatibility.json)

### Pretrained InternImage and FlowNet2 on M5

The [round 138 report](validation/round138/README.md) covers eight extension imports across seven repositories. All eight previously failed to load. They now run in both placement modes. Five integrations share related deformable attention code. The separate [compiler suite](evidence/round138/compatibility.json) still passes 400 of 400 cases.

- [x] **U03** · Run all 30 DCNv3 blocks of pretrained InternImage-T on a photo. All 1,000 logits agreed within 0.0000015. Compile both FlowNet2 bindings and the deformable attention packages without editing upstream files.
- [x] **U01** · Pass checked size and stride vectors, boolean kernel arguments and dynamic shared-memory views. Verify FP32 and FP16 gradient exports against CPU controls.
- [x] **U02** · Run Liger's tanh GeGLU and tiled SwiGLU kernels with padded rows.
- [x] **U04** · Run both adaptive filters in the full AdaCoF network with seeded weights.
- [x] **U07** · Apply softcapping before attention bias. Match all 164 tested token choices on small Gemma 2 and Gemma 3 configurations.

**U03 remains partial.** The compiler can follow a bounded build helper and counted host loops. Builds requiring arbitrary code generation, external CUDA libraries or opaque C++ objects still fall outside its supported subset.

### Package discovery and Pointcept in the 0.33 development build

The [round 137 report](validation/round137/README.md) separates complete model forwards from individual operator tests. All five benchmark targets remain met. The broad feature counts are unchanged.

- [x] **U03** · Load all 16 Pointcept exports from the unedited build declaration and run Cls26, Cls38 and Cls50. All 120 logits agreed exactly with the seeded control. Resolve 11 additional operator modules and both RAFT correlation bindings.
- [x] **U01** · Synchronize shared tile reuse in loops and validate scratch reads across launches. Run larger thread-local arrays and preserve checked threshold comparisons.
- [x] **U02** · Run three additional Flash Linear Attention kernels with padded row strides, including two using Triton libdevice.
- [x] **U04** · Run the original SoftSplat summation and 81-channel correlation forwards through CuPy launch wrappers.
- [x] **U07** · Compare two pretrained decoders and a seeded Mistral sliding-window model against eager MPS. All 246 top choices agreed on the tested positions.
**U03 remains partial.** General build programs, external libraries and arbitrary C++ host control flow are still unresolved. RAFT's partial edge tile reads an uninitialized shared element and is rejected. [Measured results](evidence/round137/results.json) · [Regression tests](evidence/round137/validation.json) · [Compiler suite](evidence/round137/compatibility.json)

### PointMLP and decoder transfer in the 0.33 development build

All five software items gained coverage. The [new tests](validation/round136/README.md) ran with implicit CPU fallback disabled. The broad support counts above are unchanged.

- [x] U01 · Preserve the ordering of widened FP32 distances, large finite sentinels, NaN and infinity. Enforce kernel launch bounds.
- [x] U02 · Run exact GeGLU and expand a finite Flash Linear Attention tuning grid with explicit platform settings.
- [x] U03 · Run **9/9 PointNet++ and 9/9 OpenPCDet batch exports** at three sizes. Resolve PointNet++ from both the original JIT loader and the package declaration. Three [PointMLP forwards](validation/round136/README.md#pointmlp-transfer) matched the sampling control exactly in both placements.
- [x] U04 · Run the original SepConv forward with live tensor owners, a typed scalar and a wrapped current stream.
- [x] U07 · Check dynamic per-head bias and cached generation. All **129/129** top choices matched eager MPS across [three decoders](validation/round136/README.md#transformers-attention). Pythia used bounded native FP32 operations to preserve numerical agreement.

Source and installed wheel each passed [676 tests](evidence/round136/validation.json) and [400 compatibility cases](evidence/round136/compatibility.json). [Qwen logits](evidence/round136/generate.json) and the [FastWan video hash](evidence/round136/m5.json) matched the previous build.

### Point Transformer in the 0.33 development build

- [x] U03 · Automatically discover a local CUDAExtension, link seven C++ and six CUDA units and run **all ten Point Transformer exports**. The [full segmentation model](validation/round135/README.md) ran unchanged in both placements with initialized weights. All 4,096 predicted classes and all logits matched the control.
- [x] U01 · Lower bounded thread-local arrays and larger shared arrays. Parallel synchronization checks cut the warmed model median from 1,338 to 223 ms in dynamic placement, with [identical outputs](evidence/round135/segment.json).
- [ ] U01 and U03 · The [four Chamfer extensions](evidence/round135/chamfer.json) passed 24 of 32 shapes. Eight attempted uninitialized reads and were rejected before committing results. General build programs, foreign libraries and unsupported device operations keep these broader items open.

Source and installed wheel each passed [667 tests](evidence/round135/validation.json) and [400 compiler checks](evidence/round135/compatibility.json) with automatic CPU fallback disabled. · [M5 benchmark](evidence/round135/m5.md)

### Earlier changes in the 0.33 development build

[Eight model configurations](validation/round134/README.md) passed on the M5, up from one on v0.32. Five used downloaded weights and three used small initialized configurations. Five additional upstream components passed, up from zero. Both builds ran the same inputs with automatic CPU fallback disabled.

- [x] U07 · Complete the [shared KV cache matrix](validation/round134/README.md#attention-cache-coverage). All 192 cases passed with direct reads, including both output-only and log-sum-exp requests. Verify composed masks, soft caps and sinks on unchanged Transformers code.
- [x] U01 · Compile byte buffers and fixed-width register operations. Check signed values, output boundaries and rollback on invalid boolean results.
- [x] U02 · Execute the two original discrete diffusion Triton kernels at three widths, including the 25-argument gated variant.
- [x] U03 · Exercise bool, signed and unsigned byte tensor bindings in [generated extension wrappers](tests/test_compiler_composition.py). No new third-party build was tested here.
- [x] U04 · Run EccoMamba, DehazeSNN and ASSANet layers with tensor-backed arguments on the active queue.
- [ ] The five broader compiler milestones still have the [limits listed below](#remaining-feature-boundaries). The cache matrix covers specific choices of layout, rotary encoding and visibility. Arbitrary kernel source remains outside its scope.

Source and installed wheel each passed [659 tests](evidence/round134/validation.json) and [400 compiler cases](evidence/round134/compatibility.json). [M5 results](evidence/round134/m5.md) · [Reproduction instructions](validation/round134/README.md#reproduce)

### What changed in v0.32

Source and wheel each passed [649 tests](evidence/round133/validation.json) and [400 compiler cases](evidence/round133/compatibility.json) with automatic CPU fallback disabled. [Validation and reproduction](validation/round133/README.md) · [M5 report](evidence/round133/m5.md)

- [x] U07 · Run a FlexAttention training module unchanged and compare 54 forward and first-derivative cases with CPU FP64. Check rotary appends through sliced cache views.
- [x] U03 · Resolve nested project headers, tensor rank and stride. Reject linked paths, parent traversal and invalid axes.
- [x] U02 · Execute 10 of 10 fresh Triton exports across five dtypes. The v0.31 benchmark wheel ran 6 of 10.
- [x] U01 · Check 64-bit population count, leading zeros, first set bit and bit reversal against integer references.
- [x] U04 · Compile and launch multiple named template kernels from a CuPy source module on MPS.

The five software items have new passing subcases. The original broader targets remain open in the [feature matrix](COMPATIBILITY.md). The previous v0.31 benchmark used a wheel whose CUDA prelude differed from the tagged source. This release removes the duplicate definitions and adds a [Git and wheel check](validation/round133/verify_release.py).

### What changed in v0.31

- [x] Source and wheel each passed 638 regression tests and 400 compiler cases with implicit CPU fallback disabled.
- [x] [Five new compatibility tests](validation/round132/README.md#compatibility-checks) went from zero passing on v0.30 to five passing on v0.31. These tests are separate from the [400 compiler cases](evidence/round132/compatibility.json).
- [x] U01 and U02 now handle more device math, including masked vector arithmetic. U03 and U04 handle simple conditional build flags in inline extensions and CuPy modules.
- [x] U07 now reuses reserved storage across updates of 1–8 tokens. [Twelve chunk benchmarks](evidence/round132/chunks.json) preserved the exact KV tensors.
- [x] [Qwen2.5 warm decoding reached 5.07× native MPS](PERFORMANCE.md#faster-decoding-on-m5). Qwen3 reached 4.36×. All four checkpoints retained the previous MetalPort output hashes.
- [ ] The broad software items below remain partial. The [device check](evidence/round132/after.json) still shows one MPS device, no native MPS graph API on this build, no CUDA devices, NCCL or TensorRT installation.

### What changed in v0.30

- [x] Source and wheel each passed 627 tests and the same [400 compiler checks](evidence/round131/compatibility.json) on M5 with implicit CPU fallback disabled.
- [x] [Packed projections](validation/round131/README.md) handle aligned input views, ordinary parameter bias and batches of 1, 2, 4 or 8 vectors. An exact 12-bit cache can fall back to checked BF16 storage.
- [x] [Four models](PERFORMANCE.md#compact-projections-on-m5) retained their earlier MetalPort logits and KV cache hashes while using 22–25% less extra cache memory. The [CLI check](evidence/round131/generate.json) also reproduced all 32 Qwen tokens and logits with packing on and off.
- [ ] The optional cache still uses additional memory. Results on other Apple GPUs and PyTorch versions remain unverified. The broader compatibility milestones are unchanged.

### What changed in v0.29

- [x] The release wheel passed 622 regression tests and [400 compiler checks](evidence/round130/compatibility.json) on M5.
- [x] [Native attention checks and explicit prefill](benchmarks/community/README.md#earlier-1024-token-benchmark) for the older BF16 Qwen benchmark.

- [x] [Batched validation](validation/round130/README.md) reduced the time for eight predictions with a fresh weight cache by 33–44% across four models. All four matched the v0.28 output hashes.
- [ ] Weight packing still requires additional memory. Other GPUs and PyTorch versions need their own validation.

### What changed in v0.28

- [x] The release wheel passed 611 regression tests and [400 compiler checks](evidence/round129/compatibility.json) on M5.
- [x] [Cached Qwen target](PERFORMANCE.md#packed-linear-weights-for-decoding) exceeded 3× native MPS for eight warm FP32 predictions on Qwen2.5 and Qwen3 on M5.
- [x] [Four pretrained models](validation/round129/README.md) matched MetalPort logits and final cache contents exactly with and without weight packing, including a separate 64-token prompt continuation.
- [ ] The first call still pays for validation and storage. Other chips and PyTorch versions need separate testing. The broader compatibility milestones remain unchanged.

### What changed in v0.27

- [x] Reuse reserved space for compatible Transformers caches with `--compiler --reserve-kv`. [Qwen2.5, Qwen3 and TinyLlama](validation/round128/README.md) matched the default MetalPort logits and cache contents byte for byte.
- [x] 604 regression tests and [400 compiler cases](evidence/round128/compatibility.json) passed on the M5.
- [x] Qwen2.5 reached 2.40× native MPS for eight tokens after a 4,096-token prompt in v0.27. [Later results](#what-changed-in-v028) cleared 3×.

### What changed in v0.26

The v0.26 wheel passed 597 regression tests and [400 of 400 compiler checks](evidence/round127/compatibility.json) with implicit MPS fallback disabled. The seven partial milestones retain their broader scope.

- [x] [Tiled attention](validation/round127/README.md) for selected FP32, FP16 and BF16 inputs, including sliding windows and boolean masks.
- [x] Direct block-sparse reads for aligned FP16 and BF16 tiles.
- [x] Combined rotary encoding, single-token cache append and grouped attention for eligible contiguous caches.
- [x] [Pretrained transfer checks](PERFORMANCE.md#tiled-prefill-and-fused-decoding) on Qwen, TinyLlama, Gemma 3, SDXL Turbo, HunyuanVideo and FastWan.
- [ ] U07 remains partial. Wider heads, unrecognized mask layouts, arbitrary cache updates and gradient support still need work. The faster unmasked route is opt-in because it changed SDXL output.
- [ ] The 720p FastWan speed target remains open. Changing the FastWan schedule did not improve the tested layer.

### What changed in v0.25

- [x] **Dense FP32 attention** matched native MPS outputs across 16 additional layout cases. At 1,024 and 2,048 tokens on the M5 it ran [1.78× and 2.11× faster](PERFORMANCE.md#dense-attention-and-long-context-generation).
- [x] **Grouped attention** shares cache reads across query heads. [Qwen2.5-0.5B-Instruct](PERFORMANCE.md#long-context-generation) generated the same eight tokens as native MPS from a warm 4,096-token cache. The new path preserved the previous build’s logit hash.
- [x] **Padded prompts** work for the tested Transformers 4.57.3 causal inference path. [GPT-2 and Qwen3-0.6B](validation/round125/README.md) matched all 274 CPU token choices in the [updated run](evidence/round126/models.json).
- [x] **Release validation** passed 591 regression tests and [400 compiler checks](evidence/round126/compatibility.json) on the M5 using the v0.25 wheel with implicit MPS fallback disabled.

### Five compiler targets met

The [fixed compatibility benchmark](benchmarks/compatibility/README.md) improved from 138/400 to **400/400** with implicit CPU fallback disabled. All five thresholds passed from source and an extracted wheel with new input values. The wider feature milestones retain their original scope.

- [x] U01 · CUDA device source **100/100**, target 95. Includes bounds guards before shared-memory barriers.
- [x] U02 · Triton **100/100**, target 95. One exported pointwise program per KernelBook repository.
- [x] U03 · PyTorch inline extensions **50/50**, target 45. These are generated KernelBench submissions.
- [x] U04 · CuPy **50/50**, target 48. One RawKernel per public project.
- [x] U07 · Attention **100/100**, target 99. Outputs, normalization statistics and masked rows checked.

### New project checks after v0.21

The [five-project test](benchmarks/transfer/README.md) passed on the M5 with automatic fallback off and unchanged upstream files. Four projects use smaller configurations with initialized parameters. The language checkpoints use full precision for agreement with the CPU. [Recorded results](evidence/transfer/results.json) include the lower-precision misses, 563 passing regression tests and a repeat of the 400 compiler cases.

- [x] U01 · RWKV v4 ran a recurrent CUDA kernel through a C++ wrapper with caller-provided output.
- [x] U02 · Ladder ran both Triton residual additions per layer with a single rank.
- [x] U03 · SSN ran an inline CUDA extension and produced 3,072 matching superpixel labels.
- [x] U04 · Neighborhood Attention Transformer ran ten CuPy kernels per image.
- [x] U07 · Pythia matched 84 of 84 top token choices. The extra SmolLM check matched 106 of 106.

### Remaining feature boundaries

The [native stream and allocator tests](validation/round123/native.py) remain separate from this benchmark.

| Item | State | Latest verified behavior | Remaining boundary |
| --- | --- | --- | --- |
| P15 | Verified | [Full 671B V3 generation on two local ranks](benchmarks/field/STREAMING.md) | Tested short prompts. U16 used a smaller model on independent devices. |
| U01 | Target met · broader support partial | [1,000 generated CUDA calls](benchmarks/field/thousand/README.md) · [Global and shared CUDA counters](benchmarks/field/TRANSFERS.md#cuda-counters-and-ptx-atomics), [64-bit global and shared reductions](benchmarks/field/ATOMIC_REPLAY.md#cuda-ptx-and-triton-atomics) | Independent rejoining of divergent threads, device libraries, wider atomics and NVIDIA parity |
| U02 | Target met · broader support partial | [Checked Triton pipeline copies](benchmarks/field/TRANSFERS.md#triton-copies), [Masked Triton atomics](benchmarks/field/ATOMIC_REPLAY.md#cuda-ptx-and-triton-atomics) | Copy overlap, general PTX, additional layouts and unrestricted tuning policies |
| U03 | Target met · broader support partial | [1,000 generated tensor wrappers](benchmarks/field/thousand/README.md) · [C++ counter wrappers and checked unsigned casts](benchmarks/field/TRANSFERS.md#cuda-counters-and-ptx-atomics), [64-bit C++ wrappers](benchmarks/field/ATOMIC_REPLAY.md#cuda-ptx-and-triton-atomics) | Arbitrary mutation and resource-owning classes, generated builds, general host code, external libraries and complex macros |
| U04 | Target met · broader support partial | [CuPy counter guards](benchmarks/field/TRANSFERS.md) and [caller profiles](benchmarks/cupy/RESTORED.md), [64-bit CuPy updates](benchmarks/field/ATOMIC_REPLAY.md#cuda-ptx-and-triton-atomics) | CUDA driver pointers, foreign streams, general binary modules, unrestricted DLPack and NVIDIA execution parity |
| U07 | Target met · broader support partial | [Streaming gradients and Gaussian scores](benchmarks/field/ATTENTION_REPLAY.md), [ARM FP32 peak gradients](benchmarks/field/ATOMIC_REPLAY.md#gaussian-peak-gradients) | Arbitrary fused layouts, general higher derivatives on the compiled path, discrete routes and general cache mutation |
| U10 | Verified | [Two native worker queues and events](COMPATIBILITY.md#native-queues-and-allocator) | Opt-in PyTorch 2.14 revision only |
| U11 | Partial | [Device branches and graph pools](benchmarks/field/GRAPH_LIFETIME.md), [strided state and packed projections](benchmarks/field/CACHE_LAYOUTS.md), [growing caches and variable batches](benchmarks/field/ATTENTION_REPLAY.md#variable-batch-sizes), [nested branch and loop guards](benchmarks/field/ATOMIC_REPLAY.md#choosing-an-attention-mode), [aligned FP32 decoding](benchmarks/field/CAUSAL_REPLAY.md), [batched BF16 decoding](benchmarks/field/BF16_REPLAY.md), [mixed lengths, transactions and event handoff](benchmarks/field/MIXED_REPLAY.md) | Other dtypes and layouts, parallel mixed batches, arbitrary commands, general stream and RNG dependencies |
| U12 | Blocked | [Three real TensorRT references and one reviewed plugin](benchmarks/field/rtx/README.md#tensorrt) | Direct plan execution and opaque plugins |
| U14 | Verified | [Native counters, default pool and pinned transfers](PERFORMANCE.md#native-queues-and-held-out-kernels) | Opt-in build, no custom CUDA pools |
| U15 | Blocked | [Two-device host staging and single-rank NCCL](benchmarks/field/rtx/README.md#physical-sharding) | Two NVIDIA GPUs, two Macs and cross-environment fault comparisons |
| U16 | Verified | [Physical sharding and recovery on M5 and 4070](benchmarks/field/rtx/README.md#physical-sharding) | Small two-rank model. The 671B result used local ranks |
| U17 | Partial | [1,000 new PTX and cubin pairs](benchmarks/field/thousand/README.md) · [400 kernels compared on the 4070, driver checks and isolated traps](benchmarks/field/rtx/README.md#cupy-and-binary-execution) | Broader code generation, instruction, linking and driver behavior |

## How to work this list

Work in numerical order. Record the old failure, implement a shared route, test valid and invalid inputs, and save numerical, device, overhead and regression evidence. Keep original scripts and weights intact. Use source and dynamic placement on the M5 with implicit MPS fallback disabled. Check a held-out use where practical. Only check an item once the stated behavior works and the evidence is linked. A checked subtask leaves the broader item open. Record any hard dependency and move to the next actionable item, then revisit open items. Keep emulated behavior distinct from native support. Do not publish automatically.

## Original partial support milestones

- [x] **P01 FlashAttention** — Check dense, packed KV/QKV, grouped heads, unequal lengths, local and causal windows, softcap, ALiBi and cache updates against independent references. Keep ragged and sparse work visible in U08.
- [x] **P02 xFormers** — Validate grouped 5D attention, block diagonal batches, upper-left and lower-right causal alignment, local and padded biases, and split outputs. Preserve optional imports.
- [x] **P03 Triton elementwise** — Extend the [vector grammar](metalport/vector_plan.py) to more indexing, conditionals, casts and multiple outputs. Prove address and alias safety on unseen source.
- [x] **P04 Triton reductions** — Cover multiple axes and stages, non-power-of-two sizes, mixed precision accumulation, scans and tails with masking tests.
- [x] **P05 Triton matmul** — Generalize beyond one reviewed loop. Verify batched, strided, transposed and fused epilogues with odd sizes and measured accumulation error.
- [x] **P06 Triton softmax** — Derive semantics for unseen kernels, multi-block rows, arbitrary row widths and masks. Verify stability and memory bounds.
- [x] **P07 Custom CUDA extensions** — Expand reviewed loader support to additional ABI families, inline and packaged loaders. Test unseen callers and reject changed semantics.
- [x] **P08 CuPy** — Generalize arrays, device ownership, indexing and launch handling beyond fingerprinted modules. Check aliasing, lifetimes and transfers.
- [x] **P09 FP8** — Verify E5M2, scale layouts, saturation, nonfinite values, checkpoint loading and numerical impact on real models beyond the E4M3FN probes.
- [x] **P10 BF16** — Exercise autocast, mixed operands, reductions, normalization and attention across models. Report every deliberate upcast and reject silent downgrades.
- [x] **P11 Mamba** — Broaden scan state sizes, grouped B/C layouts, segmented recurrence and Mamba-2. Compare full prefill, incremental tokens and state values.
- [x] **P12 MMCV** — Extend deformable convolution, ROI alignment, NMS and related vision operators. Check detections against independent controls.
- [x] **P13 CUDA graphs** — Detect eligible eager paths beyond the reviewed decoder. Verify state, RNG and repeated updates without advertising graph capture.
- [x] **P14 Backward operators** — Implement additional inference-time gradient primitives with independent gradient checks, shape and padding coverage.
- [x] **P15 DeepSeek-V3** — Verify the original model beyond the linear operator, including MLA, experts, routing, cache and real checkpoint shards.
  - [x] **P15-A** · Run reduced generation and real V3/R1 layer 3 with checkpoint-backed routing.
  - [x] **P15-B** · Match 20 five-token prompt batches to CPU on two local ranks in both placements.
  - [x] **P15-C** · Load and generate with the full pretrained 671B checkpoint, including all ranks and cache layers. [Both local ranks and 61 cache layers passed](benchmarks/field/STREAMING.md) using on-demand weight reads.
  - [x] [Round 120](PERFORMANCE.md#two-rank-deepseek) — Four-layer synthetic generation, then pretrained V3 and R1 layer 3 with packed rank-local expert caches.
  - [x] [Round 119](PERFORMANCE.md#packed-experts-on-m5) — Exact live routing and prefix preservation with eight resident packed experts and independent CPU arithmetic.
  - [x] [Round 118](PERFORMANCE.md#separate-checkpoint-files) — Whole-expert ownership with live layer 3 routing, exact caches and CPU reference checks.
  - [x] [Two-rank validation](PERFORMANCE.md#live-routing-and-checkpoint-partitions) — Live routing during prefill and cached decode with 23 participating experts in layer 3.
  - [x] [M5 verification](PERFORMANCE.md#native-queues-and-held-out-kernels) — Split all nine active layer 3 experts for a cached token in both checkpoints.

## Original unsupported features and new implementations

- [ ] **U01 CUDA C++ translation** — Build a validated compiler path for source, memory spaces, launch geometry, barriers and numerical semantics. Expand conformance toward arbitrary kernels. File fingerprints alone do not qualify.
  - [x] **U01-A** · Translate the reviewed CUDA C++ kernels and verify both input sizes.
  - [x] **U01-B** · Build all 200 device entries on Metal and verify 40 reviewed executions.
  - [x] [29 upstream CUDA C++ entries](benchmarks/field/compiler_pair/README.md) passed 116/116 paired cases on each Mac build.
  - [ ] **U01-C** · Handle arbitrary CUDA language features, external SDK calls and device linking.
  - [x] [Size and stride vectors, shared views and boolean launch arguments](validation/round138/README.md)
  - [x] [Compatibility benchmark](benchmarks/compatibility/README.md) · 100/100 on the M5 from source and wheel.
  - [x] [Round 123](PERFORMANCE.md#compiler-transfer-and-direct-cache-reads) — 364 warps across four block sizes passed votes and compaction. Split masks worked and two invalid masks preserved outputs.
  - [x] [Round 122](PERFORMANCE.md#compiler-extensions-on-m5) — Four block widths passed contended histogram and shuffle checks. Six shared and global compare-and-swap elections passed. Width-eight shuffles and signed extrema passed separate boundary tests.
  - [x] [Round 121](PERFORMANCE.md#compiler-validation-on-m5) — Eight kernels across 24 cases. Static and dynamic shared memory, global atomics, synchronization, 3D launches, switch and loop control passed. All 23 invalid calls preserved outputs.
  - [x] [Round 120](PERFORMANCE.md#scalar-device-helpers) — Bounded prior-definition calls with scalar arguments, fused multiply-add, min, max and reciprocal square root.
  - [x] [Round 119](PERFORMANCE.md#multi-output-cuda-extensions) — Separate bounded stores, alias rejection and offset-aware Metal launches.
  - [x] [Round 118](PERFORMANCE.md#loop-coverage) — Named grid strides, checked terminal increments and overflow guards.
  - [x] [M5 verification](PERFORMANCE.md#native-queues-and-held-out-kernels) — Translate the three pointwise kernels in the unchanged PyTorch extension example.
  - [x] [Guarded updates](COMPATIBILITY.md#guarded-local-assignments) to initialized mutable FP32 locals with paired RawKernel and extension tests.
  - [x] [Complete FP32 branch trees](COMPATIBILITY.md#complete-cuda-branch-trees) for a local or a final output in checked lane-local kernels.
  - [x] [Named one-dimensional launch geometry](COMPATIBILITY.md#named-launches-and-static-branches) with checked ceiling division.
  - [x] [Uniform shared-memory phases](COMPATIBILITY.md#uniform-shared-memory-phases) with disjoint source and destination arrays, including reuse after a barrier.
  - [x] [Independent shared arrays](COMPATIBILITY.md#multiple-static-shared-arrays) with a single uniform barrier and checked pointer qualifiers.
  - [x] [Explicit FP32 row pitches](COMPATIBILITY.md#explicit-row-pitches), including offsets, transpose and preservation of padding.
- [ ] **U02 General Triton compilation** — Support intermediate representation, control flow, autotuning, memory and synchronization semantics beyond selected AST patterns. Run unseen packages.
  - [x] **U02-A** · Execute the original Triton reference suite.
  - [x] **U02-B** · Match all 200 additional exported pointwise programs to independent references.
  - [x] [17 upstream Triton entries](benchmarks/field/compiler_pair/README.md) passed 68/68 paired cases. The native LLVM path passed all 60 primary cases and all eight additional SwiGLU cases.
  - [ ] **U02-C** · Support general Triton JIT, arbitrary synchronization, autotuning and target-specific operations.
  - [x] [Liger GeGLU and tiled SwiGLU with padded strides](validation/round138/README.md)
  - [x] [Compatibility benchmark](benchmarks/compatibility/README.md) · 100/100 on the M5 from source and wheel.
  - [x] [Round 123](PERFORMANCE.md#compiler-transfer-and-direct-cache-reads) — 40 matrix cases matched exactly. Two original DeepSeek V4 normalization kernels ran 36 times with a shared helper.
  - [x] [Round 122](PERFORMANCE.md#compiler-extensions-on-m5) — Seven upstream variants load together. Multi-warp reductions, matrix tiles, tuning and invalid scratch checks passed.
  - [x] [Round 121](PERFORMANCE.md#compiler-validation-on-m5) — Local specialization and ahead-of-time exports ran the same Python caller. Three original vLLM kernels passed in FP32, FP16 and BF16.
  - [x] [Round 120](PERFORMANCE.md#mixed-triton-rows) — Per-input widening checks, independent pitches, FP32 accumulation and exact FP16 interpreter comparisons.
  - [x] [Round 119](PERFORMANCE.md#compiling-liger-softmax) — Typed row operations, loop-carried values, reductions, indirect addresses and barrier-ordered writes checked against Triton.
  - [x] [Round 118](PERFORMANCE.md#loop-coverage) — Masked tile-count and offset loops, including branch-free bodies, interpreter comparisons and an unchanged Liger strided update.
  - [x] [M5 verification](PERFORMANCE.md#native-queues-and-held-out-kernels) — Tune checked pointwise programs on scratch storage with bounded caching.
  - [x] [Tiled row loops](COMPATIBILITY.md#fused-tiled-row-loops) with one uniform boolean branch and no loop-carried data.
  - [x] [Launch-selected loop stops](COMPATIBILITY.md#launch-selected-triton-loop-stops) for single-role constexpr arguments in checked vector programs.
  - [x] [Induction comparisons](COMPATIBILITY.md#named-launches-and-static-branches) in bounded vector loops, including nonnegative remainders.
  - [x] [Bounded literal vector loops](COMPATIBILITY.md#literal-triton-loops-and-multidimensional-cuda-wrappers) and [two-output RMS](COMPATIBILITY.md#two-output-triton-rms-normalization) on supported layouts.
  - [x] [Feature flags with loop limits](PERFORMANCE.md#triton-loops-with-feature-flags) with invalid variants rejected at launch.
- [ ] **U03 Unknown CUDA extension translation** — Automatically resolve bindings, build flags, multiple sources, layouts and dispatch without hand-authored project rules.
  - [x] **U03-A** · Run the reviewed extension bindings and original loaders.
  - [x] **U03-B** · Resolve every export in 200 wrappers and verify 40 reviewed executions. [Output checks now cover all 200 wrappers](benchmarks/field/README.md#extensions).
  - [ ] **U03-C** · Reproduce arbitrary build systems, native dependencies, lifetimes and ABI behavior.
  - [x] [DirectVoxGO extension tests](validation/round204/README.md) and [typed field replacement](tests/test_round204.py)
  - [x] [Swin window operations on square grids](validation/round174/README.md#swin-window-merge)
  - [x] [Pretrained InternImage-T and eight extension integrations](validation/round138/README.md)
  - [x] [Pointcept and RAFT](validation/round137/README.md) · Read extension factories, recursive sources and package mappings. Run a 19-file extension, a multi-launch ROI pool and packed tensor accessors. Keep the edge-tile rejection in the negative tests.
  - [x] [Point Transformer](validation/round135/README.md) · Resolve the complete 13-source extension from the original setup declaration. Verify all ten exports at three sizes and run both placement modes without editing the model.
  - [x] [Compatibility benchmark](benchmarks/compatibility/README.md) · 50/50 on the M5 from source and wheel.
  - [x] [Round 123](PERFORMANCE.md#compiler-transfer-and-direct-cache-reads) — An inline two-output extension and a file-based template extension passed in both placements with scoped build flags.
  - [x] [Round 122](PERFORMANCE.md#compiler-extensions-on-m5) — Clang and LLVM linked separate translation units and ran two unmodified KernelBench examples. Missing and duplicate symbols were rejected.
  - [x] [Round 121](PERFORMANCE.md#compiler-validation-on-m5) — Clang resolved tensor allocations, geometry, a host branch and dependent launches across inline, paired and multi-source bindings.
  - [x] [Round 120](PERFORMANCE.md#scalar-device-helpers) — Inline and multi-file helper parsing, with invalid symbol collisions rejected.
  - [x] [Round 119](PERFORMANCE.md#multi-output-cuda-extensions) — All return orders for two and four outputs, a three-output extension and mixed single-tensor and vector exports in separate CUDA files.
  - [x] [Round 118](PERFORMANCE.md#loop-coverage) — Literal grids in one-dimensional wrappers after proving complete output coverage.
  - [x] [M5 verification](PERFORMANCE.md#native-queues-and-held-out-kernels) — Resolve a complete ATen registration unit through an explicit source path.
  - [x] [Paired CUDA exports](COMPATIBILITY.md#paired-cuda-exports) for allocating and caller-owned output wrappers around a single unary kernel.
  - [x] [Full-coverage zero allocation](COMPATIBILITY.md#one-dimensional-cuda-output-allocation) and independent count or output declaration order.
  - [x] [Phased empty_like bindings](PERFORMANCE.md#named-launches-and-static-branches) with named block and grid sizes.
  - [x] [Packed dim3 tensor wrappers](PERFORMANCE.md#literal-loops-and-dim3-wrappers) with verified allocation, launch bounds and contiguous buffers.
  - [x] [FP32 arguments](PERFORMANCE.md#scalar-arguments-in-tensor-bindings) across inline and multi-file bindings.
- [ ] **U04 Arbitrary CuPy RawKernel** — Validate runtime compilation, launch parameters, device interop and synchronization against CUDA.
  - [x] **U04-A** · Run the original 50 CuPy fixtures plus common inference kernels.
  - [ ] **U04-B** · Build all 200 RawKernel entries. [199 compile with caller inputs](benchmarks/cupy/RESTORED.md). Case 5 still needs source edits.
    - [x] Restore seven missing caller configurations and replay all 37 previous failures on M5.
    - [x] Verify 42/42 original numerical controls and 20/20 classifiers in each placement.
    - [ ] Resolve the invalid solver in case 5 and negative array index in case 104 upstream. Both edited variants pass two local probes each and are excluded from the unedited score.
  - [ ] **U04-C** · Emulate the NVIDIA runtime, general binary modules, device pointers and stream semantics.
  - [x] [SpikingJelly networks and recurrent neurons](validation/round204/README.md)
  - [x] [SAN classifiers, RedNet backbones and Metal queue interop](validation/round174/README.md)
  - [x] [AdaCoF end-to-end frame interpolation with seeded weights](validation/round138/README.md)
  - [x] [Compatibility benchmark](benchmarks/compatibility/README.md) · 50/50 on the M5 from source and wheel.
  - [x] [Round 123](PERFORMANCE.md#compiler-transfer-and-direct-cache-reads) — Both placements shared MPS storage, preserved explicit copies and rejected overlapping writes and unsafe view exports.
  - [x] [Round 122](PERFORMANCE.md#compiler-extensions-on-m5) — Six template launches and 16 cross-queue launches per native placement passed. Stale handles were rejected.
  - [x] [Round 121](PERFORMANCE.md#compiler-validation-on-m5) — Runtime-supplied gather and scan passed both placements. A resident tensor crossed the CuPy boundary in the combined CLI test.
  - [x] [Round 120](PERFORMANCE.md#scalar-device-helpers) — Nested helpers on offset buffers with NVRTC compilation for three targets.
  - [x] [Round 119](PERFORMANCE.md#multi-output-cuda-extensions) — Exact results and guard regions with direct writes, alias failures and six offline NVIDIA compilations.
  - [x] [Round 118](PERFORMANCE.md#loop-coverage) — Single-assignment kernel strings, 60 current-stream launches and 54 offline NVRTC compilations across 18 sources.
  - [x] [M5 verification](PERFORMANCE.md#native-queues-and-held-out-kernels) — Launch on the originating current queue with resident MPS buffers.
  - [x] [Multiple checked kernels per module](PERFORMANCE.md#multiple-kernels-in-one-cupy-module) and flexible one-dimensional length slots.
- [x] **U05 bitsandbytes INT4 and INT8** — Check NF4/FP4, nested scales, outliers, serialization and whole-model generation against quantized controls.
- [x] **U06 GPTQ, AWQ and Marlin** — Support each packed layout, zero points, groups and permutations. Validate separate checkpoints and matched precision.
- [ ] **U07 Arbitrary fused attention** — Lower unknown fused layouts, masks, rotary and cache combinations. Verify outputs and memory behavior on held-out kernels.
  - [x] **U07-A** · Match the reviewed attention layouts and cache paths.
  - [x] **U07-B** · Match 200 additional attention layouts, including score statistics, against FP32 references.
  - [ ] **U07-C** · Support arbitrary fused attention, mask code, rotary layouts, cache updates and training kernels.
    - [x] [Return dense and sparse attention probabilities](benchmarks/field/VISIBLE.md) with separate consumers and score reductions. 1,150 fused calls returned weights across two builds.
    - [x] [Eight pretrained checkpoints](benchmarks/field/TRANSFER.md#attention) passed in both placements. Checked packed rotary attention, local and global masks, speech cross-attention, full causal biases and int64 mask values that fit int32.
    - [x] [Left-padded caches](tests/test_attention_transfer.py) passed append, physical page, strided storage, rotary position and invalid metadata checks.
    - [x] First derivatives passed on all eight checkpoints with zero attention dropout. Packed and variable-length Q/K/V gradients also passed independent tests.
    - [x] [Eight additional checkpoints](benchmarks/field/ORDERED.md#eight-new-checkpoints) passed 32 inference comparisons and 32 gradient comparisons. Four used attention dropout. Both source and dynamic placement passed on two builds.
    - [x] [Unmodified FlashAttention MHA](benchmarks/field/ORDERED.md#cuda-only-wrapper) passed 52/52 projected, ragged and grouped cross-attention comparisons.
    - [x] [Bounded differentiable attention](tests/test_attention_math.py) passed seeded dropout, masked rows, grouped heads, FlexAttention modifiers and second derivatives against FP64.
    - [x] [Fuse exported attention expressions](benchmarks/field/DYNAMIC.md) with live bias and mask operands, including T5 position bias, GPT-Neo local attention and BLOOM’s flattened heads. All 100 output comparisons passed across 1,560 fused calls.
    - [x] Replay the [unchanged FlashAttention MHA module](benchmarks/field/upstream_mha.py) at changing lengths with new projection weights. All 48 FP16 and BF16 comparisons passed.
    - [ ] Lower unfamiliar score reductions, arbitrary CUDA or Triton kernels, additional rotary and cache layouts and fused training outside the tested bounds.
  - [x] [Gemma 2 softcapping with additive bias and cached windows](validation/round138/README.md)
  - [x] [Shared and strided KV appends](validation/round134/README.md#cache-memory-and-latency) · Check identical outputs and log-sum-exp at four lengths through 32,512 tokens, with no separate KV prefix buffers at launch.
  - [x] [Compatibility benchmark](benchmarks/compatibility/README.md) · 100/100 on the M5 from source and wheel.
  - [x] [Round 123](PERFORMANCE.md#compiler-transfer-and-direct-cache-reads) — Nine indexed attention cases passed. Six cache sizes matched v0.20 exactly in both builds.
  - [x] [Round 122](PERFORMANCE.md#compiler-extensions-on-m5) — Nine masked GQA and 12 rotary cache cases passed. Invalid page sharing was rejected before writes.
  - [x] [Round 121](PERFORMANCE.md#compiler-validation-on-m5) — Torch FX score and mask graphs passed 24 cases. Separate original vLLM rotary kernels fed compiled attention at three lengths and three dtypes.
  - [x] [Round 120](PERFORMANCE.md#shared-query-reads) — All four physical KV order pairs, asymmetric projections, and bitwise checks across 48 short-query cases.
  - [x] [Round 119](PERFORMANCE.md#long-context-attention) — Bounded temporary storage across head groups, additive masks, Qwen suffix and shuffled page tables.
  - [x] [Round 118](PERFORMANCE.md#short-grouped-queries) — One to eight query positions, transposed KV, per-query masks, and an opt-in Transformers backend.
  - [x] [Segmented mask packing](COMPATIBILITY.md#segmented-mask-packing) and isolated versus batched BF16 prefill for the tested explicit masks.
  - [x] [Dense grouped-query decode](COMPATIBILITY.md#dense-grouped-query-decode) for single-position FP16 and BF16 inference with 1,024–4,096 keys and optional shared boolean masks.
  - [x] [Parallel paged decode](COMPATIBILITY.md#parallel-paged-decode) with bounded partial storage, tail intervals and separate log normalizers.
  - [x] [Compensated BF16 dot products](COMPATIBILITY.md#bf16-paged-dot-products) and 48 greedy tokens on six Qwen prompts per placement. Exact intermediate parity remains open.
  - [x] [Custom page masks](COMPATIBILITY.md#custom-masks-on-paged-attention) for flat boolean batches and single-request packed masks with shared-prefix and empty-row tests.
  - [x] [Batched paged prefill](PERFORMANCE.md#prefill-from-page-tables) with variable query counts, causal suffixes, left windows and unmasked cross-attention.
  - [x] [Batched paged decode](PERFORMANCE.md#batched-decode-from-page-tables) with shared prefixes, uneven lengths and Qwen cache transfer.
  - [x] [M5 verification](PERFORMANCE.md#native-queues-and-held-out-kernels) — FlashInfer single-request ALiBi, including base-two normalizers.
  - [x] [Partitioned vLLM decode](PERFORMANCE.md#crossing-the-attention-partition-boundary) across the 512-token boundary in all 24 Qwen layers.
  - [x] [Split attention state](PERFORMANCE.md#flashinfer-split-cache-and-metal-merge) with grouped queries, normalizers and masked updates.
- [x] **U08 Variable-length and sparse FlashAttention** — Check ragged inputs, empty segments, block tables, sparse indexing and isolation. Avoid global dense padding.
  - [x] [Ragged KV and QKV](tests/test_flash_inference.py), including zero-length segments, independent sequences and equal-length batching.
  - [x] Paged and sparse indexing, ownership checks and memory measurements.
- [x] **U09 Sparse and atomic operations** — Cover indexed reductions, sparse convolution and contended updates. Check deterministic contracts and numerical bounds.
- [x] **U10 Streams and events** — Verify dependency ordering, waits, completion queries, timing and buffer lifetime with concurrent work.
  - [x] [M5 verification](PERFORMANCE.md#native-queues-and-held-out-kernels) — Two worker queues and the default queue in an opt-in PyTorch 2.14 build.
  - [x] [Fresh synchronized timing pairs](PERFORMANCE.md#default-queue-timing-pairs) and repeat reads on the default queue.
  - [x] [Repeated timing pairs](PERFORMANCE.md#repeated-timing-and-storage-release) and reclamation at untimed fences.
- [ ] **U11 CUDA graph capture and replay** — Preserve addresses, mutable inputs, state and replay behavior. The opt-in [MPSGraph bridge](benchmarks/field/REPLAY.md) handles fixed inference graphs.
  - [x] **U11-A** · Replay on native buffers with stable addresses, new input values and ordered state updates. Reject changed storage.
  - [x] **U11.7** · [Compare stream ordering, aliases and pool lifetimes](benchmarks/field/rtx/README.md#graph-lifetime) with CUDA.
  - [x] **U11-B** · Check 12,288 replays using [first-layer Qwen weights](evidence/field/graph-replay.json) at six lengths in FP16 and FP32 against eager inference.
  - [x] [Qwen generation with replayed feed-forward layers](benchmarks/field/REPLAY.md#token-generation-with-decode-layer-replay) · 96 sequences matched eager MPS. Prompt processing, attention and KV updates stayed in PyTorch. [Gemma 3](benchmarks/field/REPLAY.md#transfer-to-gemma-3) needed a narrower replay path for BF16 on the earlier build. Its eager FP16 control failed.
  - [ ] **U11-C** · Cover full decoder capture, RNG, graph pools, stream ordering and arbitrary device operations.
    - [x] [Support independently padded rows and row-level cache updates](benchmarks/field/MIXED_REPLAY.md#quality-checks). Verify forks, reordering, late errors, replacement and pauses at capacity. Preserve FP32 scores across the [missed attention transition](benchmarks/field/MIXED_REPLAY.md#an-fp32-failure-the-token-check-missed).
    - [ ] Support parallel mixed-length execution, arbitrary mask layouts and sliding-window caches in the aligned decoder.
    - [x] [Align incremental decoder arithmetic with full-prefix inference](benchmarks/field/CAUSAL_REPLAY.md). Test real autoregressive steps, changed context lengths and rollback after writes.
    - [x] [Compare every layer of the live cache](benchmarks/field/CAUSAL_REPLAY.md#inspecting-the-stored-cache-directly) with a fresh forward. All 2,254 prefixes on seven models had equal keys, values and next-token logits.
    - [x] [Resolve the 12 BF16 discrepancies](benchmarks/field/BF16_REPLAY.md#original-configurations). Reproduce every old error, then verify the same token histories and independent generation with the original batch sizes, capacities, checkpoints and attention backends.
    - [x] [Reproduce the four FP32 failures in the historical sweep](benchmarks/field/CAUSAL_REPLAY.md#the-earlier-batch-discrepancies). The [batch-aware attention experiment](benchmarks/field/CAUSAL_REPLAY.md#matching-the-original-batch-more-closely) reached zero measured error across all 24 trials against the original batch. It processes examples serially.
    - [x] [Share rollback snapshots for dynamic prefixes](tests/test_dynamic_spans.py) while checking every destination's actual bounds.
    - [x] [Stage updates to dynamic cache inputs](benchmarks/field/VISIBLE.md) across 12 write patterns. Verify partial and full slices, checked reads and recovery after failed steps.
    - [x] [Capture the full FP32 decoder step](benchmarks/field/TRANSFER.md#decoder-replay) through the LM head and KV writes. All 6,144 choices matched on six checkpoints. Five passed the complete numerical test on both builds.
    - [x] [Replay whole backbones](benchmarks/field/TRANSFER.md#backbone-replay) on eight additional checkpoints, with changed inputs, two shapes and two PyTorch builds.
    - [x] [Check RNG, pools and ordering](tests/test_graph_program.py) for FP32 uniform and normal draws, serial scratch reuse and fenced native streams on the supported 2.14 build.
    - [x] [Ordered ATen replay](benchmarks/field/ORDERED.md#decoder-checks) matched all logits and caches for 8,192 FP32 steps on eight decoders, including Pythia-410M. All 256 backbone replays matched on 16 checkpoints.
    - [x] BF16 passed 32/32 prompts. FP16 passed 31/32 with ordinary attention and 32/32 with FP32 attention on both sides. Pythia-160M produced nonfinite values in eager and replayed FP16 on PyTorch 2.9.1. Widening attention alone also passed 1,024 longer-run steps.
    - [x] [ATen graph tests](tests/test_graph_aten.py) passed generator isolation, index preflight, stable views, position IDs and state-only updates.
    - [ ] Resolve [numerical drift in the original MPSGraph compiler](benchmarks/field/TRANSFER.md#numerical-limits). The ordered backend uses separate MPS operations.
    - [x] [Export one symbolic inference graph](benchmarks/field/DYNAMIC.md) per model and mode. Batches and declared token lengths varied across 100 exact MPS replays. All 40 invalid batches were rejected across both modes.
    - [x] Verify four held-out checkpoints on two builds. Seven of eight passed on the first wheel. Fix Whisper Small’s symbolic stride failure on PyTorch 2.9 and verify all eight without editing model code.
    - [x] [Export fixed inference callables](benchmarks/field/MIXED_REPLAY.md#guarded-callable-capture) across 15 checkpoints and two PyTorch builds. All 120 changed-input replays matched eager outputs.
    - [x] [Lift registered buffers and group synchronous replays](benchmarks/field/MIXED_REPLAY.md#state-across-graph-calls). Test variable compaction down to zero rows and restore both stages after 120 late failures.
    - [x] Check [explicit MPS generators](tests/test_graph_generators.py) and [transactional RNG recovery](tests/test_graph_transaction.py). Verify [event dependencies](benchmarks/field/MIXED_REPLAY.md#native-queue-handoff) for pure ATen graphs with 768 exact gated MLP results on the supported 2.14 build.
    - [ ] Cover unrestricted device commands, data-dependent control flow, asynchronous mutable state and RNG dependencies, and general pool semantics.
- [ ] **U12 TensorRT** — Investigate supported interchange and engine execution. Check against real engine outputs. Importing an exported graph alone does not validate a serialized TensorRT plan.
- [x] **U13 General FP8 arithmetic acceleration** (emulation measured, no native speedup) — Measure native or explicitly emulated arithmetic across formats and kernels, including speed and memory versus dense control. Conversion alone does not qualify.
- [x] **U14 CUDA memory APIs** — Validate allocator statistics, pools, pinned memory and asynchronous transfers. Never fabricate device properties or counters.
  - [x] [M5 verification](PERFORMANCE.md#native-queues-and-held-out-kernels) — Default MPS caching pool, eight byte counters and pinned asynchronous round trips on the opt-in build.
  - [x] [Checked host pinning](PERFORMANCE.md#pinned-host-transfers) on a capable allocator and explicit synchronization for round trips.
- [ ] **U15 Multi-GPU and NCCL** — Validate real communication, collectives and peer ordering across devices. A single M5 cannot verify this.
- [x] **U16 Distributed sharding** — Verify multi-rank checkpoint loading, partitioned inference, communication and failure handling on multiple devices.
  - [x] **U16-A** · Partition weights and execute the reviewed rank-local paths.
  - [x] **U16-B** · Verify 200 collectives, invalid operations and peer-loss recovery in each placement on one GPU.
  - [x] **U16-C** · Demonstrate recovery, sharding and performance across independent physical accelerators.
  - [x] [Round 120](PERFORMANCE.md#two-rank-deepseek) — Two rank-local state dictionaries, 603 sums and 32 gathers per worker, plus three-rank peer loss tests.
  - [x] [Round 119](PERFORMANCE.md#sharing-one-m5) — Disjoint Qwen files, owner-routed packed experts and peer disconnects on a single GPU.
  - [x] [Round 118](PERFORMANCE.md#separate-checkpoint-files) — Separate rank-local Qwen files, whole-expert dispatch, callback recovery and rejection after peer loss.
  - [x] [Two-rank validation](PERFORMANCE.md#live-routing-and-checkpoint-partitions) — All Qwen layers and checkpoint entries partitioned between CPU and MPS, including a peer disconnect in a separate test.
  - [x] [M5 verification](PERFORMANCE.md#native-queues-and-held-out-kernels) — Multi-file block-scaled experts across Gloo CPU and MPS ranks.
  - [x] [Two-rank CPU and MPS inference](PERFORMANCE.md#qwen-across-two-local-processes) with separate checkpoint slices, Gloo broadcast and reduction, cached Qwen generation and failure handling.
  - [x] [Every Qwen gated MLP](PERFORMANCE.md#splitting-all-qwen-feed-forward-layers) across local CPU and MPS ranks.
  - [x] Verify [whole-model loading, inference and real worker exits](benchmarks/field/rtx/README.md#physical-sharding) on independent accelerators for the small decoder.
- [ ] **U17 CUDA binaries and PTX** — Test PTX and binary execution separately, including ABI and driver behavior. Source translation does not qualify.
  - [x] [Load textual PTX via CuPy](benchmarks/field/PTX.md) and verify the supported subset on M5 without CUDA source at launch.
  - [x] Run all 400 pinned PTX files against CPU references on M5, including the 160 previously rejected at import.
  - [x] **U17-A** · [Load and execute CUDA 12.6 containers and selected standalone SM89 binaries](benchmarks/field/BINARY.md). Check results, parameter layouts and truncated buffers on Metal.
  - [x] [Recheck all 273 previous rejections](benchmarks/field/SM89.md) in both machine-code layouts and test rollback on unsupported device calls.
  - [x] [Verify nested loops, split pointers and unrolled tails](benchmarks/field/BINARY.md#nested-and-unrolled-loops) in both machine-code layouts, including rollback for a stuck inner loop on a standalone cubin.
  - [x] [Translate direct device calls and check return addresses](benchmarks/field/SM89_CALLS.md). Probe all 115 call sites in the 49 passing kernels with internal functions and test rollback on corrupted returns.
  - [x] [Run the first 71 kernels with recognized internal functions](benchmarks/field/SM89_HELPERS.md) in both layouts. The inputs reached 9 of the 129 newly probed call sites, including a forced slow path.
  - [x] [Load all 400 fixed images](benchmarks/field/SM89_STORAGE.md) and reject 110 malformed variants. Of the seven more kernels found to contain device functions, four passed. The additional inputs reached all eight call sites in those four kernels.
  - [x] Exercise the 91 additions across 192 seed pairs in both layouts and verify rollback on invalid shared memory, block dimensions and uninitialized register reads.
  - [x] **U17-B** · [Run all 400 fixed kernels without embedded PTX](benchmarks/field/SM89_FINAL.md) in both machine-code layouts on both PyTorch builds. Independently replay the 394 prior passes and test the six additions on 512 more pairs of seeds.
  - [x] Probe all 259 return sites across 78 images. Inputs alone reached 112, including all seven in the newly passing images. The other 147 required diagnostic copies that forced a branch.
    - [x] [Run the same 400 kernels on ten additional targets](benchmarks/field/ARCHITECTURES.md) and require completion before committing ordered-grid writes.
  - [ ] **U17-C** · Cover broader PTX modules, machine instructions and driver interactions. The numerical and device fault comparison passed for the fixed panel.
  - [x] [Exercise compiled binary modules](benchmarks/field/rtx/README.md#cupy-and-binary-execution) with driver-level checks for arguments, memory, launches and device faults.
- [x] **U18 Training and backpropagation** — Build separate autograd-capable paths. Verify gradients, optimizer states, mixed precision, checkpoint resumption and convergence.

## Model validation queue

These are independent end-to-end tests. Use them as transfer cases for the items above. Only mark a model complete after a real upstream inference path passes with pretrained weights. Record dependency and hardware limits separately.

- [x] DeepSeek-V3 and R1 — Both original 671B checkpoints generated two tokens through all 61 layers using on-demand weight reads. See [V3](benchmarks/field/STREAMING.md), [R1](benchmarks/field/R1.md) and [layer 3 controls](PERFORMANCE.md#deepseek-v3-and-r1-expert-residency). Long-form reasoning and NVIDIA parity remain unverified.
- [x] FLUX — [FLUX.2 Klein 4B](COMPATIBILITY.md#flux2-klein-inference-setup) text-to-image only. Prompt encoding on CPU, BF16 generation on MPS. Editing, larger variants and FLUX.1 remain unverified.
- [x] Wan 2.2 — [TI2V 5B text generation with Euler](PERFORMANCE.md#wan-22-with-flow-match-euler), 640 × 384, 17 frames. Independent CPU UMT5 prompts and a shared untiled MPS decode. Default UniPC, high resolution and image conditioning remain unverified or failed.
- [x] HunyuanVideo — [1.5 text to video](PERFORMANCE.md#hunyuanvideo-text-to-video), Q4_K_M transformer, 384 × 224 and 17 frames. CPU prompt encoding, 20 guided steps and an untiled MPS decode. Directional prompt adherence was imperfect. Full resolution, longer clips, glyphs and image conditioning remain unverified.
- [x] LTX-Video — [2B text generation](PERFORMANCE.md#ltx-video-text-generation) with separately encoded CPU prompts and the pretrained Diffusers pipeline. Image conditioning and other variants remain unverified.
- [x] Stable Diffusion XL — [SDXL Turbo](PERFORMANCE.md#sdxl-turbo) only. Base, refiner and custom pipelines remain unverified.
- [x] SAM 2 — [2.1 Tiny image masks](PERFORMANCE.md#sam-21-image-segmentation). Video tracking remains untested.
- [x] Gaussian Splatting — [Splatter Image predictor and renderer](PERFORMANCE.md#splatter-image-gaussian-rendering) with SH degree 1.
- [x] FlashInfer — [FastVideo single-request prefill](PERFORMANCE.md#fastvideo-flashinfer-on-fastwan) in pretrained dense FastWan via a test hook. Full runtime and serving remain unverified.
- [x] vLLM — [vLLM Metal 0.35.0](validation/round74/README.md), one pretrained Qwen request with FP32 configured. CUDA engine translation and serving remain open.
- [x] Unsloth — [Python loader on MLX](validation/round73/README.md) with pretrained Qwen and greedy generation. CUDA inference, training and fine-tuning remain open.
- [x] ComfyUI custom nodes — [IFRNet-S and AMT-S video interpolation](PERFORMANCE.md#comfyui-video-interpolation) as direct node calls. The AMT checkpoint needs a scoped legacy OrderedDict alias. Complete UI workflows and other nodes are unverified.

## Progress log

- **Baseline** — [Round 21](evidence/round21/results.json) and [compatibility guide](COMPATIBILITY.md). The M5 passed 163 tests. No blanket compatibility or automatic success rate is assumed.

### Round 22

[Measurements](PERFORMANCE.md#attention-and-multi-output-kernels) · [Raw evidence](evidence/round22/results.json) · [Reproduction](validation/round22/README.md)

- **P01** — The previous path rejected grouped heads and ragged APIs. [Tests](tests/test_flash_inference.py) now check suffix alignment, grouped and packed inputs, windows, softcap, ALiBi and contiguous cache updates. No paged cache, fused rotary or dropout. Reading device offsets synchronizes the host.
- **P02** — [Grouped and segmented xFormers checks](tests/test_xops_blocks.py) pass. The 24 Qwen and MiniLM comparisons across P01 and P02 matched native MPS exactly. Optional imports remain opt-in. MiniLM ran slower.
- **P03** — Two upstream three-output definitions previously rejected by the planner passed 60 M5 cases. [Tests](tests/test_vector_extended.py) cover predicates, address ordering, in-place swaps, alias rejection and guard regions. Only a checked linear indexing subset is supported.
- **P04** — [Multi-axis scans and reductions](validation/round22/scans.py) passed 24 cases including partial tiles. Accumulation is FP32. Static tiles are limited to two axes per program. No cross-program synchronization.
- **Regression** — 174 tests passed. All 44 previous artifact checks matched, with 30 additional fixture checks and four optional xFormers checks. The model queue stays open. No new full application was tested.

### Round 23

- **P05** — The previous runtime rejected all three [matrix fixtures](validation/round23/fixtures.py). The new [planner](metalport/matrix_plan.py) accepts guarded 2D and batched loops with checked strides and activation epilogues. All 16 cases matched native MPS, including selected Qwen and MiniLM weights. [Measurements](PERFORMANCE.md#masked-matrix-products) and [raw evidence](evidence/round23/results.json) cover the CPU FP64 errors, timings and 10 prior Triton checks. All 178 tests passed. No general Triton compiler or full model support is implied.

### Round 24

- **P06** — All [four row programs](validation/round24/fixtures.py) previously needed review. Direct and three-pass programs now support dense rows, causal limits and clamped int32 prefixes in the checked grammar. [36 MPS cases](evidence/round24/results.json) passed with padded rows and guard checks. 34 matched native MPS exactly. The largest difference was 1.87e-9. [Precision and latency limits](PERFORMANCE.md#stable-row-softmax) matter for very wide rows. All 182 tests and 26 focused regression cases passed.

### Round 25

- **P07** — The unchanged RAFT-Stereo demo previously failed to import the packaged sampler for `reg_cuda`. Its [verified binding](metalport/extensions.py) now routes to [a horizontal correlation sampler](metalport/corr_sample.py). The corrected shader matched every gather output in six full runs. [Measurements](PERFORMANCE.md#stereo-correlation-sampling) include both competitor failures, CPU error, latency and the rejected rounding variant. [File and inline calls](validation/round25/loaders.py) passed 12 positive and 18 rejection cases. StyleGAN2's fixed output hash matched. All 186 tests passed. The loader still requires reviewed sources and default options. Unknown extension translation remains U03.

### Round 26

- **P08** — [CuPy arrays and narrow 1D launch handling](COMPATIBILITY.md#checked-cupy-arrays) now work beyond whole-module fingerprints. The [pinned addition example and a second bounded kernel](validation/round26/README.md) previously failed preparation. All 18 numerical cases matched NumPy exactly on MPS. The [190-test suite](evidence/round26/results.json) covered ownership, copies, aliases, lifetime, indexing and rejected launches. All 12 original wheel outputs matched previous MPS hashes. Four splatting comparisons stayed within 2.99e-7. This excludes arbitrary RawKernel programs, device pointers, CUDA streams and asynchronous transfer semantics.

### Rounds 27 through 29

- **P09 and P10** — [FP8 and BF16 checks](PERFORMANCE.md#precision-on-two-transformers) passed in both placements. All 196 tests passed. Query-only E5M2 weights changed logits. BF16 changed three of 47 top predictions. Both remain opt-in. Native FP8 acceleration stays open under U13.
- **P11** — [Mamba-2 130M](PERFORMANCE.md#mamba-2-generation) passed both placements with eight matching greedy tokens and 20 matching FP32 predictions. All 199 tests passed. Grouped states through 256 and segment resets are covered. Packed variable-length state returns remain unsupported.
- **P12** — [Faster R-CNN transfer](PERFORMANCE.md#faster-r-cnn-detection) passed both placements. The Metal ROI path preserved all four native MPS detections across two views. All 202 tests passed. The validation bridge does not qualify as another unchanged application. Max pooling and rotated or soft suppression remain outside scope.

### Round 30

- **P13** — [Single-replay eager selection](tests/test_eager_choice.py) preserved state and RNG in both modes. Ten unsafe variants stayed outside this route. Real capture and replay remain U11.
- **P14** — [Grid input and coordinate gradients](tests/test_grid_adjoint.py) passed the M5 with independent CPU autograd comparisons. The [208-test suite and timings](PERFORMANCE.md#routing-and-explicit-gradients) cover inference calls. Training stays open.
- **P15 remains partial** — [One pretrained router and two small MLA implementations](PERFORMANCE.md#deepseek-v3-component-results) passed the scoped checks. A full checkpoint would require hundreds of GB for storage and a larger memory or sharding setup. This Mac has 32 GB unified memory and about 77 GiB free disk space. The small transformer uses synthetic weights.

### Round 31

- **U01 and U04 remain partial** — The [CUDA C subset compiler](COMPATIBILITY.md#restricted-cuda-source-compilation) and [checked launch path](metalport/cuda_launch.py) compiled three examples. All [18 M5 cases](PERFORMANCE.md#restricted-cuda-source-compilation) passed and 210 regression tests passed. The grammar covers a single static tile, uniform barrier and bounded arithmetic. General memory spaces, control flow, complex C++ and a CUDA comparison remain open. No new model counted.

### Round 32

- **U02 remains partial** — [Validated boolean constexpr choices](COMPATIBILITY.md#triton-constexpr-choices) and 64-bit index casts passed [60 paired upstream cases](PERFORMANCE.md#triton-constexpr-specialization). The 212-test suite passed. General Triton compilation, autotuning and arbitrary synchronization remain open.

### Round 33

- **U03 remains partial** — [New generated bindings](COMPATIBILITY.md#generated-tensor-bindings) passed [24 cases](PERFORMANCE.md#generated-tensor-bindings) and the 214-test suite. Only single-function tensor wrappers qualify. General host logic, multiple launches, arbitrary flags and layouts remain open.
- **U04 remains partial** — The round 31 subset runs on Metal. This host has no CUDA device for matching runtime compilation and stream semantics. Arbitrary RawKernel, pointers and stream interop remain unsupported.

### Round 34

- **U05** — [Bit-packed checkpoint and row INT8 checks](PERFORMANCE.md#quantized-nanogpt) passed on 24 projection matrices and two prompts in both placements. The 216-test suite passed. [Explicit loading](COMPATIBILITY.md#quantized-checkpoint-subset) supports the tested layouts. Four-bit weights expand before execution, INT8 uses FP32 partial products and the full bitsandbytes package remains outside scope.

### Round 35

- **U06** — [Three INT4 layouts](PERFORMANCE.md#packed-qwen-projections) passed the scoped checks, including grouped zero points, non-monotone group indices and Marlin permutations. Official Qwen GPTQ and AWQ checkpoints passed full inference. Marlin used two separately packed projection checkpoints. The 218-test suite passed. The loader decodes to FP32. Native INT4 execution and full Marlin inference are outside this result.

### Round 36

- **U07 remains partial** — Both rotary layouts, local, causal and unrestricted queries and page-crossing appends passed. Unknown fused source and arbitrary mask conventions remain open.
- **U08** — [KV pages, sparse indexing and memory checks](PERFORMANCE.md#paged-and-sparse-attention) passed in both placements. [Tests](tests/test_paged_attention.py) cover shared prefixes, empty sequences, duplicate indices and rejected writes without mutation. The 220-test suite passed. The block-sparse helper is explicit and page metadata synchronizes to the host.

### Round 37

- **U09** — [Indexed sums and means](COMPATIBILITY.md#indexed-reductions) passed on both placements, including real voxel pooling, [sparse convolution and a single-destination contention check](PERFORMANCE.md#contended-scatter-on-point-clouds). Ordered results repeated exactly. Unordered sums varied. The 222-test suite passed.

### Rounds 38 through 40

- **U10 and U14 remain partial** — [Queue events and memory](PERFORMANCE.md#default-queue-and-interchange) passed with one queue. Event timing stalled in PyTorch and is disabled. No independent streams, concurrency checks, pool or peak counter. [Transfer checks](evidence/round42/results.json) passed after synchronization. Pinning returned an unpinned tensor. Asynchronous overlap remains unverified.
- **U11 and U12 remain open** — No MPS graph capture API here. [ONNX projection interchange](validation/round38/README.md) passed, but TensorRT and reference plan outputs are absent.
- **U13** — [Two FP8 formats and two scaling contracts](PERFORMANCE.md#fp8-arithmetic-versus-dense-projections) passed as explicitly emulated arithmetic. No native FP8 acceleration was demonstrated. Dense models retain their defaults. The 226-test suite passed.
- **U15, U16 and U17 remain open** — [Device probe](validation/round42/capabilities.py) found one MPS device, no CUDA build, zero CUDA devices and no NCCL. CPU Gloo is present. Multi-device sharding, peer ordering, native NVIDIA PTX execution and CUDA binary ABI checks still require different test infrastructure.
- **U18** — [Single-device training](PERFORMANCE.md#single-device-training) passed gradients, AdamW state, convergence and exact checkpoint replay with FP32 and mixed BF16. The 228-test suite passed. This is a narrow opt-in path. Inference adapters have no blanket backward support.

### Rounds 41 and 42

- **SAM 2.1** — The [short-query layout guard](COMPATIBILITY.md#short-query-layout) recovered all six masks on a single photograph. Twenty layout probes and held-out Qwen and MiniLM checks passed. The 230-test suite passed.
- **Gaussian Splatting** — The [two-output adapter](COMPATIBILITY.md#legacy-gaussian-rasterization) ran an unchanged pretrained predictor and renderer. Radii and visibility matched the CPU implementation across three views. The 232-test suite passed. CUDA output equivalence and general gsplat support are open.

### Round 43

- **Stable Diffusion XL** — The [one-step Turbo checkpoint](PERFORMANCE.md#sdxl-turbo) completed the original Diffusers pipeline with CUDA placement calls. Both MetalPort placements produced the same output tensor as native MPS across three fresh processes. This does not validate arbitrary SDXL checkpoints, CUDA kernels or fine-tuning. The runtime was unchanged from round 42.

### Round 44

- **P15 remains blocked at full scale** — 32 GB unified memory and 69 GiB free disk at this check. The full checkpoint still requires substantially more storage and memory or verified sharding.
- **U01, U03 and U04 remain partial** — [Guarded CUDA tiles](PERFORMANCE.md#partial-cuda-blocks-and-vector-padding) now admit short final blocks with explicitly initialized inactive lanes, uniform barriers, local FP32 values and conditional expressions. Both CuPy and the inferred tensor wrapper passed. All 48 cases matched NumPy. General C++, arbitrary block geometry, conflicting writes, dynamic shared memory and execution against CUDA remain open.
- **U02 remains partial** — Corrected long one-dimensional constant padding in masked vector operations. Both placements matched all 1,027 post-inference MiniLM maxima. This is an operator transfer check. No additional model group was closed. All 236 tests passed. Next, extend the checked compiler to a new bounded launch geometry or reduction pattern and keep unknown synchronization and memory access outside the supported subset.

### Round 45

- **P15 remains blocked at full scale** — The current 32 GB M5 with 69 GiB free storage still cannot hold the full checkpoint. Prior component evidence is unchanged.
- **U01 and U04 remain partial** — [Rectangular grids](COMPATIBILITY.md#rectangular-grids) now support independent X and Y tail guards, contiguous and transposed reads and writes, and per-axis broadcast inputs. All [56 MPS cases](PERFORMANCE.md#rectangular-cuda-launches) passed against NumPy. The held-out bias and transpose operation matched CPU on pretrained MiniLM and FastWan query projections. All 239 tests passed. No new model group was closed. Shared tiles in two dimensions, general reductions, arbitrary launch syntax and a CUDA runtime reference are still open. Next, test an independently checked block reduction or shared-memory transpose before admitting further synchronization patterns.

### Round 46

- **P15 remains blocked at full scale** — With 32 GB unified memory and 69 GiB free storage, the full DeepSeek-V3 checkpoint still requires a larger host or verified sharding and additional storage.
- **U01 and U04 remain partial** — [Block reductions](COMPATIBILITY.md#block-reductions) now support checked sums, minima and maxima with a uniform barrier at every level. All [54 M5 cases](PERFORMANCE.md#cuda-block-reductions) matched the reference tree. A held-out kernel passed eight FastWan and Qwen normalization checks, though native normalization remained faster. All 242 tests passed. No additional model group was closed. Next, extend U03 to infer compact per-block output allocations in tensor wrappers. Keep arbitrary synchronization, device interop and CUDA hardware equivalence open.

### Round 47

- **P15 remains blocked at full scale** — This 32 GB M5 still has about 69 GiB free storage. The full checkpoint needs additional storage and a host with enough memory or verified sharding.
- **U03 remains partial** — [Compact allocation](PERFORMANCE.md#compact-cuda-extension-outputs) passed all 30 M5 checks with both loader families, guarded tails and a full-block kernel. General C++ binding inference, multiple CUDA translation units and arbitrary layouts remain open.
- **ComfyUI custom nodes** — [IFRNet-S and AMT-S](PERFORMANCE.md#comfyui-video-interpolation) both completed unchanged node inference in both placements. Fixed inconsistent FP32 grid sampling and avoided redundant device transfers during direct CPU state copies. AMT-S required a temporary serialization alias in the validation harness. Full UI workflows, other resolutions and CUDA equivalence remain unverified. The earlier 192 × 112 AMT CPU reference failed its validity check. All 249 tests passed.
- **Next** — Continue U01 and U04 with checked shared-memory transposes or additional launch geometries. Exercise U02 on previously unseen Triton source. Keep the remaining video pipelines on the end-to-end queue.

### Round 48

- **U01 and U04 remain partial** — [Shared transpose tiles](COMPATIBILITY.md#shared-transpose-tiles) now compile to direct stores after checking the square launch, swapped coordinates and barrier. [All 42 cases](PERFORMANCE.md#shared-cuda-transpose-tiles) matched NumPy. Bias and transpose also matched CPU on MiniLM and FastWan projections. These are operator tests. All 252 tests passed. Arbitrary shared memory, synchronization, interop and CUDA hardware comparison remain open.
- **Next** — Exercise the Triton compiler on unseen upstream code. Keep the full DeepSeek-V3 checkpoint blocked until storage and memory or sharding are available.

### Round 49

- **U02 remains partial** — [Triton row addressing](COMPATIBILITY.md#triton-row-operations) and bounded Metal fusion passed [72 Liger Kernel cases](PERFORMANCE.md#triton-row-arithmetic) across FP32, FP16 and BF16. The operator file was unchanged and the test isolated its helper imports. Both explicit forward and backward calls matched the rounded CPU reference. This does not close the Unsloth model group or establish a general Triton compiler. All 255 tests passed in the working tree and again against the extracted wheel, with implicit MPS fallback disabled.
- **Next** — Validate additional row patterns with runtime scalars or a two-dimensional program grid on independent upstream kernels. Continue working through fused attention and the unverified model queue. Full-scale DeepSeek-V3, CUDA hardware parity and multi-device tests still need external resources.

### Round 50

- **U02 remains partial** — [Two-dimensional Triton launches](COMPATIBILITY.md#two-dimensional-triton-grids), runtime scales, a pure device helper and staged multiple outputs passed [96 SwiGLU probes](PERFORMANCE.md#tiled-triton-swiglu) against native MPS. All 258 tests passed. The isolated definitions do not establish whole-library support or native Triton code generation.
- **P15** — Full-scale DeepSeek-V3 remains beyond the available storage and unified memory. Next, check the Wan 2.2 5B pipeline with a separately loaded text encoder.

### Round 51

- **Wan 2.2** — [Pretrained TI2V 5B text inference](validation/round51/README.md) passed placement and numerical checks in both modes. The low-resolution guided clip failed visual inspection. [Guided checks](PERFORMANCE.md#wan-22-ti2v-5b-text-inference) at larger sizes recovered the subject but retained grid and exposure artifacts. Keep this group open.

### Round 52

- **U07 remains partial** — [Single-request FlashInfer prefill and decode](COMPATIBILITY.md#single-request-flashinfer-attention) passed [60 operator cases and cached generation](PERFORMANCE.md#flashinfer-single-request-attention). Both modes matched all eight native Qwen tokens. All 262 tests passed. The model used a test registration, so the FlashInfer application row stays open. Arbitrary fused layouts and batched serving remain unverified.

### Round 53

- **U03 remains partial** — [Multi-file CUDA bindings](COMPATIBILITY.md#multi-file-cuda-bindings) link independent tensor wrappers by signature with unique exports and checked launches. [All 12 pipeline cases](PERFORMANCE.md#multi-file-cuda-extension-timing) passed along with 264 tests. Cross-unit calls, unsupported build flags and arbitrary extension ABIs remain open.

### Round 54

- **U07 and FlashInfer** — [FastVideo on dense FastWan](PERFORMANCE.md#fastvideo-flashinfer-on-fastwan) exposed a query-length restriction in cross-attention. Fixed independent, unpositioned query lengths. The unmodified FastVideo backend now processes all transformer attention calls through a test hook. Both modes produced identical latents and frames to native MPS. All 265 tests passed. This qualifies the single-request backend on this path only. Full application startup, cuDNN and paged FlashInfer serving remain open.

### Round 55

- **Wan 2.2 remains under review** — The [independent reconstruction test](validation/round55/README.md) preserved a real nine-frame FastWan clip at 34.91 dB. The 320 × 192 guided run still failed visual inspection with FP16 denoising. Keep the original scheduler and defaults unchanged until the cause is isolated.

### Rounds 55 and 56 follow-up

- **Wan 2.2** — The [BF16 native MPS control](PERFORMANCE.md#wan-guided-failure-controls) reproduced the failed guided output byte for byte. The cause remains unresolved.
- **U07 remains partial** — [Packed attention masks](COMPATIBILITY.md#packed-single-request-masks) handle rows crossing byte and tile boundaries. All [24 cases](PERFORMANCE.md#bit-packed-attention-masks) matched boolean masks exactly. All 267 tests passed. This reduces stored mask size while adding work to unpack it. General attention compilation remains unverified.

### Round 57

- **LTX-Video** — The pretrained [2B text pipeline](PERFORMANCE.md#ltx-video-text-generation) passed both placements. All 17 frames matched native MPS, mpsify and TorchDevice exactly. Median times differed by less than 0.2%. A separate 25-frame 512 × 320 sample passed visual inspection. The FP32 T5 encoder ran explicitly on CPU before video generation. Other checkpoints and image conditioning remain open.

### Round 58

- **U01 and U04 remain partial** — [CUDA grid-stride loops](COMPATIBILITY.md#cuda-grid-stride-loops) now lower to direct Metal indexing after validating the loop and launch. [All 20 cases](PERFORMANCE.md#cuda-grid-stride-indexing) matched NumPy and native MPS exactly. Both competitors lacked CuPy. The full suite passed 269 tests. This does not validate arbitrary CUDA source, NVRTC or device interoperation.
- **Remaining limits** — Full DeepSeek-V3 and R1 still exceed the 32 GB M5 and approximately 35 GiB free disk. The [device checks](validation/round42/capabilities.py) identify a single MPS device, no CUDA driver path or NCCL, and no public independent MPS streams or MPS graph capture here. Real TensorRT plan validation needs an engine and matching NVIDIA reference runtime. Keep software gaps and unresolved video quality separate from these hardware constraints.


### Round 59

- **U16 remains partial** — [Explicit Gloo sharding](COMPATIBILITY.md#two-rank-cpu-and-mps-sharding) passed a two-rank layer test and an eight-token Qwen transfer with one partitioned layer. Both placements preserved token IDs. Full generation was about 17% slower than single-device MPS. [Failure checks](validation/round59/README.md) cover phase disagreement, missing weights, invalid inputs, computation failure, stale groups and a peer leaving. All 271 tests passed. The two processes used one Mac and one GPU. U15 still requires multiple GPUs and NCCL.
- **Next checks** — Revisit general CUDA and Triton translation with unseen packages. Preserve the guided Wan failure as a regression case. Qualify the remaining application paths independently and retain the accelerator and driver dependencies above.

### Remaining model prerequisites

- **DeepSeek-V3 and R1** need a larger weight store and multi-accelerator or staged loading. The [24-layer Qwen MLP split](PERFORMANCE.md#splitting-all-qwen-feed-forward-layers) and [bounded expert loading](COMPATIBILITY.md#demand-loading-for-routed-experts) do not establish full-model capacity.
- **Wan 2.2** — [Euler generation](validation/round82/README.md) passed the short visual check. The [original UniPC run](PERFORMANCE.md#wan-reference-spatial-resolution) failed. The solver change is explicit in the validation harness. The default pipeline remains unchanged.
- **HunyuanVideo** — The [original 1.5 checkpoint](https://huggingface.co/hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v/tree/286be7ce72277246578a3e3cc2487e95ddae5bcf) totals 53.37 GB. The [tested staged workflow](validation/round89/README.md) uses a 5.09 GB packed transformer plus 15.02 GB of temporary text weights and a 5.04 GB VAE. The verified prompt embeddings can be reused for this case. Encoding a different prompt requires the text weights again.
- **vLLM** — Keep the [three original operator wrappers](PERFORMANCE.md#paged-cache-and-short-query-attention) and the [native Metal engine](PERFORMANCE.md#native-apple-inference-on-qwen) distinct from executing the CUDA engine.
- **Unsloth** — The [original Triton RMS functions](PERFORMANCE.md#translated-rms-on-qwen) passed separately. The actual package used MLX here. Its CUDA training path remains unverified.

### Round 60

- **FLUX.2 Klein 4B** — The [pretrained distilled text-to-image pipeline](PERFORMANCE.md#flux2-klein-4b) passed both modes with implicit MPS fallback disabled. Native MPS, both MetalPort modes, mpsify and TorchDevice produced identical 384 × 384 tensors. A separate 768 × 576 image passed visual inspection. CPU prompt encoding took 29.20 s outside the generation timings. The additional Diffusers wheel was kept in the workspace. The runtime and 271-test suite are unchanged from round 59.
- **Remaining queue** — DeepSeek-V3/R1, Wan 2.2, HunyuanVideo, vLLM and Unsloth remain unverified at the stated scope. Approximately 28 GiB of disk space remain. Prioritize the existing Wan inputs and smaller library-level callers before larger downloads.

### Round 61

- **P15 component verified** — [Pretrained DeepSeek-V3 layer 3 MoE](PERFORMANCE.md#deepseek-v3-pretrained-expert-routing) ran all eight selected experts and the shared branch for one synthetic input in both modes. The 256-vector router test agreed on all 2,048 choices. Only one input had every active branch evaluated.
- **U16 component verified** — [Explicit block-scaled FP8 sharding](validation/round61/README.md) passed on local CPU and MPS ranks. Misaligned partitions reconstructed exactly and inconsistent scale keys failed on both ranks. Local Gloo was slower than unpartitioned MPS. All 274 tests passed.
- **Still open** — P15 and U16 need broader validation. Try the matching pretrained MLA projections with a cache update and compare a full block against a CPU reference. Full-scale V3/R1 and multi-accelerator qualification still need more hardware. This Mac has 32 GB of unified memory, about 27 GiB of free storage and one GPU. The remaining end-to-end queue is unchanged.

### Round 62

- **P15 block verified** — Both original MLA implementations, caches, residuals and all active experts ran together in a [pretrained layer 3 block](PERFORMANCE.md#deepseek-v3-pretrained-transformer-block). All 24 routing decisions matched and both modes reproduced a full pass through cached decoding. The shared meta loader now rejects unscaled FP8 and supports explicit empty caches. All 277 tests passed.
- **P15 remains partial** — This covers three synthetic positions with 22 routed experts. Arbitrary input, full checkpoint loading, generation and R1 remain open. The Mac has only 32 GB of unified memory and about 42 GiB of free storage. Continue with U01 and U04 launch semantics while full-scale execution remains blocked.

### Round 63

- **U01, U03 and U04 components verified** — [Launch-sized shared memory](COMPATIBILITY.md#dynamic-shared-memory-tiles) works in four checked kernels and two tensor wrappers. All [132 cases and eight feature checks](PERFORMANCE.md#launch-sized-cuda-shared-memory) passed in both modes. Native RMS normalization remains faster on the larger features. All 280 tests passed.
- **Remaining scope** — Multiple shared allocations, arbitrary memory accesses, general C++ and CUDA hardware comparisons remain open. Move next to U02 packed Triton row addressing.

### Round 64

- **U02 component verified** — [Packed Triton row arithmetic](COMPATIBILITY.md#packed-triton-rows) passed 72 fused Liger cases and paired staged controls. [Pretrained Qwen generation](PERFORMANCE.md#packed-triton-projections) used the packed launcher in all 24 layers, reproduced eight tokens and showed no end-to-end speedup. All 283 tests passed.
- **Remaining scope** — The launch test uses extracted upstream definitions and a caller selected for validation. Arbitrary control flow, shared memory, synchronization and autotuning remain open. No new model group counted.

### Round 65

- **Wan 2.2 remains open** — [Four guided combinations](PERFORMANCE.md#wan-scheduler-and-guidance-controls) of scheduler shift and guidance failed visual review. The dynamic control exactly matched the original native and source failure, and the lower-shift, lower-guidance result matched between placements. No default changed. The runtime was identical to round 64. Next compare intermediate denoiser predictions on matched inputs and test the model's intended spatial and temporal range when feasible.

### Round 66

- **U07 and vLLM components verified** — Three [custom operators](COMPATIBILITY.md#paged-cache-operators) passed in two placements. The direct Metal path improved all 36 paged attention comparisons over the staged version. [Pretrained Qwen generation](PERFORMANCE.md#paged-cache-and-short-query-attention) crossed a page boundary in one layer with identical greedy tokens. A separate long-cache MPS guard reduced a reproduced severe attention error. All 290 tests passed.
- **Remaining scope** — The vLLM engine is absent. These are isolated upstream operator wrappers and an explicit Transformers transfer. General fused layouts, other cache formats, arbitrary CUDA extensions, the initial three-dimensional native SDPA crash and NVIDIA parity remain unverified. Next investigate supported queue and memory semantics without inventing counters or stream concurrency.

### Round 67

- **U10 and U14 components verified** — [Default-queue contexts and storage lifetime](COMPATIBILITY.md#default-queue-contexts-and-storage-lifetime) passed in both modes. [Diffusers transfers](PERFORMANCE.md#default-queue-lifetimes) of FastWan and Qwen query weights reproduced direct MPS output exactly. All 293 tests passed from source and from the isolated wheel. Independent queues, reliable device timing, pinned storage, allocator pools and overlapping transfers remain open.
- **Next work** — Preserve the native Wan failure and compare the denoiser against an independent reference at fixed inputs. Check unmodified application entry points for the remaining model queue. Full DeepSeek-V3, multi-accelerator sharding, NVIDIA execution and TensorRT engine comparisons still need external resources.

### Round 68

- **P15 component verified** — The [shared expert loader](COMPATIBILITY.md#demand-loading-for-routed-experts) ran a complete pretrained layer 3 for DeepSeek-V3 and DeepSeek-R1 in both placements. The eight-expert cache cut the [live MPS allocation increase](PERFORMANCE.md#deepseek-v3-and-r1-expert-residency) from 4.49 to 2.23 GiB while matching eager outputs exactly. Cache misses slowed the first decode. All 298 tests passed from source and the isolated wheel.
- **P15 remains partial** — Only the local slices for fixed inputs are available. The 32 GB M5 has about 40 GiB of free disk. A full checkpoint store and verified cross-layer loading or sharding are still required. Keep the model queue open. Next exercise U01 on previously untested launch and memory behavior, and isolate the Wan 2.2 denoiser at fixed inputs.

### Round 69

- **U01 and U04 components verified** — [Three-axis CUDA launch geometry](COMPATIBILITY.md#three-axis-cuda-launch-geometry) now supports packed permutations and one- or two-axis broadcasts on MPS. All [90 paired cases](PERFORMANCE.md#three-axis-cuda-launches) matched NumPy. The translated path had a lower warm median in 81. All 302 tests passed from source and the isolated wheel. Pitched buffers, general shared-memory code, arbitrary kernels and CUDA reference comparisons remain open.
- **Wan 2.2 remains open** — [Fixed-input denoising](PERFORMANCE.md#wan-22-fixed-denoiser-input) matched native MPS exactly at ten checkpoints in each placement. The separate translated guidance operation matched FP32 MPS. A 20-step CPU FP32 denoiser and scheduler run still failed visual review with either CPU or MPS decoding. Both controls reused the stored prompt embeddings.
- **Next work** — Check an independent text encoder path and a more representative Wan input size. Continue U01 with explicit row pitches and untouched padding tests. Full DeepSeek-V3 and R1 still need a larger checkpoint store and verified cross-layer loading. The current 32 GB machine has about 40 GiB of disk space available.

### Round 70

- **U01 and U04** — [60 pitched cases](PERFORMANCE.md#pitched-cuda-buffers) matched NumPy exactly, including padding and canaries. All 306 tests passed from source and wheel. CUDA device parity remains open.
- **Wan 2.2** — [CPU UMT5](validation/round70/README.md) agreed closely with streamed MPS conditioning. A combined native run was stopped for swap pressure. Separate 640 × 384 denoising and decoding completed but failed the visual gate.

### Round 71

- **U02 and U03** — [32 comparisons](validation/round71/README.md) passed for static loops and dim3 wrappers in both placements. All 311 source and wheel tests passed. Arbitrary loops, dispatch and unrecognized host code remain open.
- **Wan 2.2** — [40 steps](validation/round71/review.json) still produced a visible grid and clipped highlights.

### Round 72

- **U02 and Unsloth** — [Original RMS kernels](PERFORMANCE.md#translated-rms-on-qwen) passed 48 paired checks. Substitution into all 49 Qwen RMS modules preserved eight greedy IDs. All 315 tests passed from source and wheel. These are separate from full package inference.

### Rounds 73 and 74

- **Two model paths passed** — [Unsloth Python and vLLM Metal](PERFORMANCE.md#native-apple-inference-on-qwen) matched the eight-token Qwen reference at the requested FP32 setting in both modes and native controls. Automatic BF16 in vLLM diverged at token three. The unchanged runtime reuses the round 72 regression suite. Neither native path certifies CUDA translation.

### Round 75

- **U07** — [Partitioned paged attention](COMPATIBILITY.md#partitioned-attention-with-paged-caches) passed [36 operator cases](PERFORMANCE.md#partitioned-cache-decoding) and a one-layer cached Qwen transfer. Short generation is still slower than native Transformers. Both 318-test suites passed. Unknown masks and arbitrary fused attention remain open.
- **U10** — [Time-limited probes](validation/round75/watch.py) measured six nonempty pairs on each Torch version. A second read of an empty pair stalled on 2.9.1. The first read of an empty pair raised an order error on 2.14.0.
- **Wan 2.2** — [Lower guidance](PERFORMANCE.md#wan-first-frame-guidance-checks) still failed first-frame review.

### Round 76

- **U10** — [Default-queue timing pairs](COMPATIBILITY.md#timing-pairs-on-the-default-queue) now reuse the measured result after one native read. [96 pairs and 480 rereads](PERFORMANCE.md#default-queue-timing-pairs) passed on two Torch versions. All 320 tests passed from source and wheel. Re-recording, independent streams and concurrency remain open.

### Round 77

- **U14** — [Verified host pinning](COMPATIBILITY.md#verified-host-pinning) and [12 round-trip cases](PERFORMANCE.md#pinned-host-transfers) passed on isolated PyTorch 2.14.0. The installed 2.9.1 allocator failed the CPU pinning probe and now gets a clear refusal. All 322 tests passed from source and wheel on 2.9.1. Pool statistics, peak accounting and independent asynchronous overlap remain open.
- **Next** — Test a longer pretrained decode crossing the 512-token v2 boundary. Confirm any new workload fits storage and memory before running. Continue U01–U04 and keep Wan visual quality, HunyuanVideo and full DeepSeek open.

### Round 78

- **U07 transfer** — [All 24 Qwen layers](PERFORMANCE.md#crossing-the-attention-partition-boundary) passed across 512 positions with one and two partitions. The test adds double cache maintenance and remains 60–70% slower than Transformers. This extends the original operator transfer separately from vLLM Metal inference. The round 77 runtime and 322-test results are unchanged.

### Round 79

- **U01 and U04** — [Independent static arrays](COMPATIBILITY.md#multiple-static-shared-arrays) and qualified pointers support additional CUDA source. All [84 paired checks](PERFORMANCE.md#several-shared-arrays-in-one-cuda-block) matched NumPy. Source and wheel passed 326 tests. Multiple dynamic allocations, mixed phases and CUDA hardware comparisons remain open.

### Round 80

- **Wan 2.2 remains open** — [Reference spatial size at 17 frames](PERFORMANCE.md#wan-reference-spatial-resolution) still failed first-frame review. The tiled decoder raised a shape error. Ordinary decoding preserved the grid and blur. The smaller clips had tiling enabled but never crossed its dispatch threshold.

### Round 81

- **Shared correctness fix** — [Long vector padding and cropping](PERFORMANCE.md#long-vector-padding-and-cropping) reproduced 42 errors on 60 previous cases. All 120 updated checks matched CPU in both modes. All 328 tests passed from source and wheel. The video grid also occurs on CPU, so this does not close Wan.
- **Next work** — Continue compiler conformance on multi-stage shared-memory code and unrecognized bindings. For Wan isolate the late denoising divergence with a second scheduler and a trusted reference trajectory. Avoid overlapping jobs and preserve the memory limits for separate stages. Full DeepSeek, HunyuanVideo, CUDA runtime parity and multi-device validation still need the resources identified above.

### Round 82

- **Wan 2.2 TI2V 5B passed for the explicit Euler configuration** — [17 frames at 640 × 384](PERFORMANCE.md#wan-22-with-flow-match-euler) passed visual review after a shared decode. Native MPS and both placements produced identical latent bytes. The scheduler and time grid changed together. Keep default UniPC and the larger configurations open. No global override was added.

### Round 83

- **HunyuanVideo remains open** — [Capped header checks](validation/round83/README.md) matched the count of each tensor shape after 220 hypothetical QKV splits. A 25.15 GB combination is plausible. Test actual dequantization and projection mapping before full generation. The metadata checks did not change the runtime. Both round 81 suites still cover its 100 payloads.

### Round 84

- **HunyuanVideo component transfer** — [Q4_K and Q5_K Metal unpacking](COMPATIBILITY.md#gguf-q4_k-and-q5_k-unpacking) matched Diffusers exactly on [four real projection samples](PERFORMANCE.md#packed-hunyuanvideo-projections) in both modes. All 331 tests passed from source and the isolated wheel. Full conversion, internal loader integration and quality remain open.
- **Next work** — Check streamed conversion for a complete block including normalization and attention. Keep checkpoint precision differences separate from Metal errors. Continue U01–U04 on multi-stage barriers, unfamiliar bindings and new Triton control flow. P15 and multi-accelerator work still require external capacity.

### Round 85

- **U01 and U04 remain partial** — [Uniform shared memory phases](COMPATIBILITY.md#uniform-shared-memory-phases) now support alternating read and write arrays with checked barriers. All [64 cases](PERFORMANCE.md#multi-stage-shared-memory-kernels) matched NumPy and 63 had a lower median than direct MPS. All 335 tests passed from source and the isolated wheel with fallback disabled. The Wan latent and HunyuanVideo projection were operator inputs only.
- **Next work** — Test unknown extension wrappers for phased kernels and continue U02 control-flow coverage. Keep full HunyuanVideo conversion open until a complete block passes, including normalization and attention. P15 still lacks full checkpoint storage and verified multi-device execution. No full milestone or model group changed in this round.

### Round 86

- **U01, U02 and U03 remain partial** — [Named launches and static branches](PERFORMANCE.md#named-launches-and-static-branches) passed 128 comparisons against NumPy in both modes, including offset views and two real model inputs. All 339 tests passed from source and wheel. Runtime-dependent control flow, arbitrary host wrappers and CUDA parity remain open.

### Round 87

- **HunyuanVideo 1.5 remains open** — [Block zero](PERFORMANCE.md#hunyuanvideo-dual-stream-block) matched every output byte on native MPS, mpsify, TorchDevice and both MetalPort modes. The shared unpacker passed on Diffusers 0.37.1. All 1,801 destination names and shapes mapped, including held-out normalization order checks. All 340 tests passed from source and wheel. Next, exercise every block with bounded GPU memory.

### Round 88

- **HunyuanVideo 1.5 transformer verified** — [All 54 layers](PERFORMANCE.md#streaming-the-hunyuanvideo-transformer) passed using the pinned checkpoint. All 108 intermediate hashes and the final prediction matched across five paths. Source mode completed a small warm forward in 1.298 s versus 4.904 s for native MPS. Loading and unpacking account for most of the difference. [Validation](validation/round88/README.md) reused round 87's 340 passing tests from both source and wheel after confirming identical runtime hashes.
- **Still open** — Exercise pretrained prompt encoding, the denoising schedule, VAE decoding and visual review before crediting the model queue. The current loader is specific to this validation and the text states were synthetic. Check memory and disk headroom before staging the remaining weights. Continue U01–U04 on compiler control flow and unfamiliar wrappers. P15 still needs full checkpoint space and U16 needs independent devices.

### Round 89

- **HunyuanVideo 1.5 passed a scoped end-to-end test.** The [goldfish video run](PERFORMANCE.md#hunyuanvideo-text-to-video) used real prompt encoding, 40 transformer predictions, 20 scheduler updates and one shared untiled MPS decode. Both placements matched native MPS at every prediction and in the final latent file. [All 17 frames were reviewed](validation/round89/review.json). The subject remained coherent, with a direction mismatch and cropped tail. This brings the model queue to 11/12.
- **Reusable block loading** — The [scoped loader](COMPATIBILITY.md#streaming-inference-blocks) restored the original meta parameters after success or failure. A [24-layer Qwen transfer](PERFORMANCE.md#streaming-qwen-transfer) reproduced resident logits in both modes. It traded lower sampled memory for much longer inference. This does not validate multiple devices or full DeepSeek.
- **Verification** — 346 tests passed from source and the isolated wheel with implicit MPS fallback disabled. [Evidence](evidence/round89/results.json) · [Reproduction](validation/round89/README.md)
- **Next work** — Continue U01–U04 with unfamiliar extension bindings and control flow outside literal loops. Keep P15 open until the original full checkpoint can run. The remaining hardware and runtime requirements still apply.

### Round 90

- **U01, U03 and U04 remain partial** — The [CUDA checker](COMPATIBILITY.md#complete-cuda-branch-trees) accepts bounded data-dependent if/else statements when every path assigns the same destination. All [96 M5 cases](PERFORMANCE.md#cuda-branch-tree-comparisons) matched NumPy through both RawKernel and inline tensor bindings. HunyuanVideo and Wan latents were operator inputs only. All 350 tests passed from source and the isolated wheel with fallback disabled. No top-level milestone changed.
- **Next work** — Continue U02 on checked nonliteral loop bounds and U03 on unfamiliar extension signatures. Full P15 validation still needs more weight storage and a viable full-scale placement plan. No new hardware was available for CUDA or multi-device validation.

### Round 91

- **U02 remains partial** — [Launch-selected Triton stops](PERFORMANCE.md#launch-selected-triton-loop-stops) passed 128 M5 cases across two placements, including operator inputs from Wan and HunyuanVideo. All 354 tests passed from source and the isolated wheel with implicit fallback disabled. The scope excludes runtime data-dependent iteration. No top-level milestone or model group changed.
- **Next work** — Exercise U03 on additional checked scalar arguments in unfamiliar host bindings and carry U01 and U04 launch checks across both APIs. Full P15 remains blocked by checkpoint storage and full-scale placement. Multi-accelerator and CUDA runtime requirements are unchanged.

### Round 92

- [FP32 binding arguments](PERFORMANCE.md#scalar-arguments-in-tensor-bindings) passed 192 M5 cases through RawKernel, inline and multi-file loads. The source and isolated wheel suites passed 359 tests each. This extends U03 and exercises the U01 and U04 paths. Arbitrary CUDA programs remain open.
- The full DeepSeek checkpoints still exceed the available 27 GiB of storage. Continue U07 with partitioned attention results and check the remaining queue and memory APIs.

### Round 93

- U07 now supports [split attention state](PERFORMANCE.md#flashinfer-split-cache-and-metal-merge). Sixty M5 comparisons passed. All eight generated Qwen tokens matched SDPA in both placements. The Metal pair kernel improved split-cache latency but single-cache SDPA remained faster. Source and isolated wheel passed 363 tests each.
- Unknown fused layouts, arbitrary masks and paged serving remain open. Next address repeated event timing and buffer lifetime on the default queue.

### Round 94

- U10 and U14 gained [reusable timing pairs and event-fenced storage release](PERFORMANCE.md#repeated-timing-and-storage-release) on the single queue. All 96 timing intervals and 48 round trips passed. Source and isolated wheel passed 365 tests each. Multiple independent queues, allocator pools and transfer overlap remain open.
- Next test U16 across more than one split layer, including checkpoint consistency and failure handling.

### Round 95

- U16 passed [24 partitioned Qwen MLPs](PERFORMANCE.md#splitting-all-qwen-feed-forward-layers) with CPU and MPS ranks. Both placements kept all eight IDs, reduced live MPS tensor allocation by 31.8% after loading and took 3.47–3.53× as long as native. All 367 source and wheel tests passed.
- Whole-model sharding across independent accelerators remains open. No new CUDA devices or full DeepSeek checkpoints are present. Continue with combined Triton loop and branch specialization.

### Round 96

- U02 passed [384 combined loop and flag cases](PERFORMANCE.md#triton-loops-with-feature-flags) with exact FP32 values in both placements. All 370 tests passed from source and the isolated wheel. No top-level item or model group changed.
- Next extend the checked CUDA and RawKernel paths to additional common argument forms and real upstream kernels. Validate new specializations against independent controls. Full DeepSeek generation, multi-accelerator runs, real graph replay, TensorRT plans and CUDA driver execution still need capabilities beyond the current setup.

### Round 97

- U01, U03 and U04 gained [CuPy source modules and flexible length slots](PERFORMANCE.md#multiple-kernels-in-one-cupy-module). All 192 M5 cases matched NumPy. Source and isolated wheel each passed 373 tests with implicit fallback disabled.
- The checklist remains at 20 verified, nine partial and four blocked, with 11 of 12 model groups verified at the stated scope. Next use held-out upstream CUDA and Triton callers to test real argument layouts and indexing idioms. Preserve the checked memory and launch contracts. DeepSeek still needs a larger checkpoint store and full-model placement. Revisit the four runtime and hardware blockers when new resources appear.

### Round 98

- [Tests and reproduction](validation/round98/README.md) cover all nine previously partial rows. U10 and U14 passed for the native worker queues and default caching allocator on the opt-in PyTorch 2.14 build. The installed 2.9.1 environment keeps its earlier limits. Source and extracted wheel each passed 381 tests. Two queues had work pending at once in every trial. Queue switching added time.
- V3 and R1 both passed one cached token through nine split experts in pretrained layer 3. The model count stays at 11/12. Seven partial items still require broader source translation, held-out attention kernels, full checkpoints or independent accelerators. U11, U12, U15 and U17 remain blocked.

### Round 99

- [Automatic registration and fused math](PERFORMANCE.md#automatic-registration-and-fused-math) expanded U01–U04 and U07. Unchanged C++ and CUDA example files now load together from a standard Python statement. Two extracted Liger kernels, seven CUDA math functions on real video latents and capped ALiBi passed. All 387 tests passed from source and wheel.
- The five compiler and attention rows remain partial. Full-model coverage is unchanged. Next remove the predetermined expert order from Gloo workers and split prefill as well as decode.

### Round 100

- P15 and U16 passed [live expert selection and whole-checkpoint Qwen partitioning](PERFORMANCE.md#live-routing-and-checkpoint-partitions). Source and wheel each passed 391 tests. Both placements reproduced all eight Qwen tokens while reducing live MPS allocation by 36.2%. CPU staging increased latency.
- **22 verified, seven partial, four blocked.** Eleven of twelve model groups have scoped passes. V3 and R1 need a full checkpoint store and an inference plan beyond a single layer. U16 still needs independent accelerators. U01–U04 and U07 cover bounded source and attention subsets. Next test more complete upstream callers and unrecognized control flow. Keep the four external dependencies open.

### Round 101

- U02 and U07 passed [an unchanged Liger rotary module and a Qwen transfer test](PERFORMANCE.md#rotary-layouts-in-cached-generation). The two layouts have different costs. The direct FP32 layout preserved all tested cache and logit values. The converted path preserved all tokens.
- Source and wheel each passed 394 tests. No additional item or model group is closed. Next cover more complete upstream modules, especially multimodal rotary sections and fused attention with real cache layouts.

### Round 102

- U02 and U07 passed [72 multimodal rotary operator cases](PERFORMANCE.md#multimodal-rotary-sections), including the original forward and explicit backward wrappers. All 396 tests passed in source and wheel runs. The model queue remains at 11 of 12. No full multimodal generation was attempted.
- The open scope remains seven partial and four blocked. Next exercise held-out CUDA extension loaders, unrecognized control flow and fused cache layouts. Continue treating CPU and MPS on one Mac separately from peer GPUs.

### Round 103

- U01–U04 passed [24 generated arithmetic programs](PERFORMANCE.md#cross-checking-generated-source) through the Triton, CuPy and inline extension paths. The compiler rejected 120 unsafe variants per placement. All 399 regression tests passed from source and wheel.
- Seven items remain partial and four are blocked. The generated cases supplement the unchanged Liger and PyTorch files. They cannot certify arbitrary user kernels. Next check additional independent upstream CUDA files and attention cache layouts.

### Round 104

- U07 passed [144 batched page layout cases](PERFORMANCE.md#batched-decode-from-page-tables) plus all 24 cached Qwen layers. Repacking dense tensors cost more than native SDPA. The paged path remains explicit.
- Source and wheel each passed 404 tests. The counts remain 22 verified, seven partial, four blocked and 11 of 12 model groups verified at their stated scopes. Next target independent real extension loaders and attention with multiple queries per page table. Keep original DeepSeek generation, independent accelerators and NVIDIA-only comparisons open.

### Round 105

- U01 and U03 passed the [unmodified GPU MODE loader and a Qwen RMSNorm transfer](PERFORMANCE.md#gpu-mode-matrix-extension-and-qwen-transfer). Both placements matched CPU multiplication exactly on all five shapes and preserved the eight generated tokens. All 407 tests passed from source and wheel, plus four opt-in native stream and allocator checks.
- The 29 GiB available still cannot hold the full DeepSeek checkpoint. The counts remain 22 verified, seven partial, four blocked and 11 of 12 model groups verified at their stated scope. Next exercise independent control flow in upstream Triton and multi-query paged attention. Keep unrelated extension loaders, arbitrary kernels and external-device comparisons open.

### Round 106

- U01, U02 and U04 passed [guarded return tests](PERFORMANCE.md#guarded-activation-transfer) on saved video latents and synthetic arrays. The inline CUDA and Triton variants separately reproduced every MobileNetV2 logit on one image. Source and wheel each passed 411 tests. The four native queue and allocator reruns also passed.
- Counts remain 22 verified, seven partial, four blocked and 11 of 12 model groups verified at their stated scope. The new source fixtures are local. Next test independent upstream Triton control flow and multi-query paged attention. Full DeepSeek generation still exceeds available storage.

### Round 107

- U07 passed [144 paged prefill cases](PERFORMANCE.md#prefill-from-page-tables) and a Qwen2.5-0.5B-Instruct transfer using all 24 layers from prompt through cached generation. All eight greedy tokens matched. Repacking the dense cache kept generation slower than native SDPA. Both source and wheel passed 428 tests, plus four separate native queue and allocator checks.
- Counts remain 22 verified, seven partial, four blocked and 11 of 12 model groups verified at the stated scope. Full DeepSeek generation still exceeds the available 28 GiB. Next test control flow from an independent upstream Triton module and custom masks across shared pages. Keep arbitrary fused layouts and whole serving stacks open.

### Round 108

- U01 and U04 passed [guarded assignment tests](PERFORMANCE.md#guarded-activation-assignments-on-m5) on M5 after the [host checks](PERFORMANCE.md#conditional-activation-checks-on-cpu). Both generated extension and RawKernel variants preserved the ordered top five predictions on two MobileNetV3 Small views across all 28 activation sites. The native classifier was faster.
- Initial GPU contention cleared. Both source and wheel passed 432 tests, plus four opt-in native checks. The pinned competitors stopped at the missing CuPy import.

### Round 109

- U02 passed [72 CPU](PERFORMANCE.md#liger-kl-derivative-on-cpu) and [72 M5](PERFORMANCE.md#liger-kl-derivative-on-m5) comparisons with an extracted Liger KL derivative. Both input conventions matched CPU autograd on pretrained classifier targets within 4.17e-8 relative L2 on M5. This verifies an isolated operator. The pinned competitors stopped at the missing Triton import.
- Both source and wheel passed 435 tests, plus four opt-in native checks.

### Round 110

- U02 now [fuses eligible tiled row loops](PERFORMANCE.md#fusing-tiled-row-loops). All 72 byte comparisons passed. Median speedups over staged operations were 1.07× for source and 1.22× for dynamic placement. The improvement varied by shape. Source and wheel passed 437 tests each, plus four opt-in native checks.
- Counts remain 22 verified, seven partial, four blocked and 11 of 12 model groups with scoped passes. The 29 GiB available cannot hold full DeepSeek checkpoints. Next cover masked attention on shared pages and more upstream CUDA extension loaders. Keep arbitrary Triton programs and full training stacks open.

### Round 111

- U07 passed [144 masked paged prefill cases](PERFORMANCE.md#masked-prefill-from-page-tables). Both placements reproduced the eight Qwen tokens using explicit masks in all 24 layers. Repacking kept generation slower than native SDPA. Both competitors stopped at the FlashInfer import. Source and extracted wheel each passed 442 tests, plus four opt-in native queue and allocator reruns.
- The counts remain 22 verified, seven partial, four blocked and 11 of 12 model groups with scoped passes. The full DeepSeek checkpoint still exceeds the available 29 GiB. Next check additional upstream CUDA extension loaders and explicit segment boundaries for multi-request packed masks. Arbitrary fusion and serving remain unverified.

### Round 112

- U01 and U03 passed the [unchanged KernelBench addition loader](PERFORMANCE.md#kernelbench-addition-and-qwen-residuals). A separate hook replacing all Qwen residual additions preserved the eight tokens, logits and caches exactly. All 446 tests passed from source and wheel and all four native checks passed. The two-export GELU module was a negative test in this run.
- [Corrected Qwen controls](PERFORMANCE.md#matched-qwen-inference-controls) for rounds 107 and 111 now verify inference mode on both paths. Paged generation with repacking took 10–13% longer than native SDPA. The original operator measurements stand.
- Counts remain 22 verified, seven partial, four blocked and 11 of 12 model groups with scoped passes. Full DeepSeek still exceeds the 29 GiB available. Next verify multiple exports in a single source unit and segmented packing for multiple requests.

### Round 113

- U01 and U03 now run both exports of the [unchanged KernelBench GELU module](PERFORMANCE.md#kernelbench-gelu-and-siglip) that failed in round 112. The two outputs matched exactly across seven sizes in both placements. Each placement rejected eight invalid calls. General CUDA translation and unrecognized host logic remain open.
- Replacing 25 GELU sites in a separate SigLIP transfer test preserved both image rankings. Native MPS was faster in isolation and there was no clear model speedup. [All 450 tests](evidence/round113/results.json) passed from source and the extracted wheel. All four native queue and allocator checks passed.
- Counts remain 22 verified, seven partial, four blocked and 11 of 12 model groups with scoped passes. Full DeepSeek still exceeds the available 29 GiB. Next test segmented mask packing for multiple paged requests under U07.

### Round 114

- U07 now supports [segmented bit packing and explicit BF16 masks](PERFORMANCE.md#segmented-masks-and-bf16-generation). All 20 batched cases in each placement matched 60 isolated requests bit for bit. The packing loop was faster for these small batches. [All 455 tests](evidence/round114/results.json) passed from source and the extracted wheel, plus four isolated native checks.
- The two paged Qwen variants agreed exactly. One of two prompts diverged from native BF16 SDPA at token three. CPU FP64 attention reproduced the native sequence. Keep the BF16 model comparison open and investigate the first divergent layer. The earlier FP32 generation checks are separate.
- Counts remain 22 verified, seven partial, four blocked and 11 of 12 model groups with scoped passes. Full DeepSeek still exceeds the available 29 GiB. No defaults changed.

### Round 115

- U07 now uses [compensated BF16 dot products](PERFORMANCE.md#bf16-paged-attention-precision) in paged prefill and decode. On the previously failing Qwen batch, the first layer matched the rounded reference and all 16 tokens matched both native and FP64 controls. Four additional prompts passed. Logits and caches still differ from native.
- [All 458 tests](evidence/round115/results.json) passed from source and the extracted wheel. All four isolated native reruns passed. Long-context paged decode at 4,096 keys still took about four times the dense native latency. Next target the serial value reduction and verify precision on both ordinary and large-offset inputs.
- Counts remain 22 verified, seven partial, four blocked and 11 of 12 model groups with scoped passes. Full DeepSeek still exceeds the available 29 GiB.

### Round 116

- U07 [parallel paged decode](PERFORMANCE.md#parallel-paged-decode) reduced 4,096-key BF16 latency from 1.96 to 0.43 ms in source mode and 1.93 to 0.44 ms in dynamic mode. The long-prompt Qwen reruns matched eight native tokens in BF16 and FP32. [All 462 tests](evidence/round116/results.json) passed from source and wheel plus four isolated native checks.
- Two early BF16 comparisons failed before per-path diagnostics were recorded. Ten diagnostic runs per path and placement passed, as did timed reruns. Next isolate the failure with varied memory allocation order. Broader numerical parity remains open.
- Counts remain 22 verified, seven partial, four blocked and 11 of 12 model groups with scoped passes. Full DeepSeek still exceeds the available 29 GiB.

### Round 117

- U07 [direct grouped attention](PERFORMANCE.md#dense-grouped-query-decode) removed all 52 observed accuracy failures in 156 allocation probes. The eight-token Qwen test took 88.69 ms in source placement and 90.51 ms in dynamic placement. Both produced the same logits and new cache entries as paged decode, without repacking.
- The unmasked native control reproduced logit variability. The earlier nonfinite result remains unattributed. [All 466 tests](evidence/round117/results.json) passed from source and the extracted wheel plus four native reruns. Each placement also passed 72 paged decode cases and 20 batched prefill cases.
- Counts remain 22 verified, seven partial, four blocked and 11 of 12 model groups with scoped passes. Full DeepSeek still exceeds the available 30 GiB. Next resume independent CUDA launch patterns under U01 and U03.

### Round 118

- P15 and U16 now support [rank-local checkpoint files](PERFORMANCE.md#separate-checkpoint-files). Full Qwen and two pretrained DeepSeek layer probes passed. Separate expert ownership cost 31–49% more time than resident MPS. A third process exercised worker loss on loopback.
- U01–U04 gained [checked launch loops](COMPATIBILITY.md#checked-launch-loops). NVIDIA compiled 18 kernel sources for three targets. The four Metal outputs matched the Triton CPU interpreter byte for byte. The unchanged Liger scalar-update kernel passed 12 strided cases per placement. General source compilation, build resolution and NVIDIA execution remain open.
- U07 [short grouped queries](PERFORMANCE.md#short-grouped-queries) ran with shared and per-head masks. The Transformers backend reduced Qwen suffix latency by 6.5% in the source run and 3.2% in the dynamic run. Eight predictions agreed with the CPU attention reference.
- [All 481 tests](evidence/round118/results.json) passed from source and wheel, with four isolated native reruns. The counts remain 22 verified, seven partial and four blocked, with 11 of 12 model groups verified in scope. The R1 index lists 1,369,062,772,000 bytes. The development Mac has 32 GB unified memory and about 73 GiB of free disk space after cleanup.

### Round 119

- [Packed expert weights](PERFORMANCE.md#packed-experts-on-m5) cut an eight-expert cache from 1,409 MB to 352 MB. Both DeepSeek checkpoints passed the layer tests. Full generation still requires the missing model data and capacity.
- [Multi-output launches](PERFORMANCE.md#multi-output-cuda-extensions) and [Liger softmax](PERFORMANCE.md#compiling-liger-softmax) passed numerical tests. Offline NVRTC and Triton compilation provide source checks. Neither runs the generated code on NVIDIA hardware.
- [Long-context attention](PERFORMANCE.md#long-context-attention) passed both placements. [Two and three local processes](PERFORMANCE.md#sharing-one-m5) shared one physical M5.
- [496 tests per build](evidence/round119/results.json) passed, including the tiled workspace and invalid address tests. The seven parent scopes remain partial. General compilation and arbitrary attention layouts still need software work. The other unverified claims require external data or hardware.

### Round 120

- [Two-rank DeepSeek](PERFORMANCE.md#two-rank-deepseek) reproduced 16 generated tokens with small synthetic weights. Real V3 and R1 layer 3 retained exact route choices under tensor and expert sharding. Full pretrained generation remains unverified.
- [CUDA helper translation](PERFORMANCE.md#scalar-device-helpers) ran through three interfaces. [Mixed Triton rows](PERFORMANCE.md#mixed-triton-rows) passed on CPU and MPS. Neither offline compiler ran a program on an NVIDIA GPU.
- [Shared query reads](PERFORMANCE.md#shared-query-reads) preserved all 48 paired results per placement. The slower masked two-query group remains on the separate path.
- [506 tests per build](evidence/round120/results.json) passed. All seven parent items remain partial. Eleven of twelve model groups have a scoped end-to-end pass.

### Round 121

- [Compiler mode](COMPATIBILITY.md#experimental-compiler) now connects Clang CUDA, upstream Triton IR and typed C++ bindings to the same checked Metal backend. Pure attention modifiers use Torch FX.
- [One script](validation/round121/callers/end_to_end.py) exercised all five paths without importing MetalPort. The three vLLM kernels were tested directly, independently of the full model.
- [521 tests per build](evidence/round121/results.json) passed. Five compiler subtasks are verified. The broader five software requirements remain open, as do P15 and U16. PTX compilation provides no evidence of execution on NVIDIA hardware.

### Round 122

- The [same 13 inputs](validation/round122/before.py) failed compilation or binding under the tagged runtime. The local compiler executed them on the M5. This count includes seven Triton specializations of three functions.
- [537 tests per build](evidence/round122/results.json) passed with implicit fallback disabled. The mixed example also passed from the extracted wheel. [Reproduction and limits](validation/round122/README.md) cover the separate PyTorch build needed for native queues.
- Five new subtasks are checked. Each parent still has concrete gaps listed above. P15 and U16 retain their previous status.

### Round 123

- [13 previously rejected inputs](validation/round123/before.py) passed. The [mixed caller](validation/round123/callers/pipeline.py) used all five paths under both placements and both builds.
- [550 tests per build](evidence/round123/results.json) and both native queue placements passed. The [vLLM probe](validation/round123/mtp.py) launched two original methods separately from the model.
- The [cache test](PERFORMANCE.md#compiler-transfer-and-direct-cache-reads) covered up to 32,768 keys. The M5 cannot establish NVIDIA execution parity. Further software work remains in each of the five rows.
