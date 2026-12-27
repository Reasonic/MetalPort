# MetalPort compatibility plan

[Status checklist](CHECKLIST.md#partial-items) · [Evidence at the start of this plan](https://github.com/Reasonic/MetalPort/tree/539e39fdd9f2de2e893bdf657e0d10531864c0bc)

**24 of 33 milestones verified, 7 partial, 2 blocked.** The seven partial areas have passed 13 of 21 A/B/C milestones. Six passed A and B. CuPy passed A and remains at 199/200 builds for B.

**47 of 51 tasks checked.** The [M5 runs](benchmarks/field/LOCAL30.md), [follow-up](benchmarks/field/CLOSE6.md), [return analysis](benchmarks/field/RETURN_PANEL.md) and [compiler tests](benchmarks/field/gaps/README.md) established the local baseline. The [M5 and RTX 4070 Laptop GPU comparison](benchmarks/field/rtx/README.md) added 14 checks. U16 now passes its physical sharding and recovery milestone. A completed diagnostic can identify a limitation. U12.3 found missing information in the TensorRT inspector, so importing a serialized plan remains blocked.

## Work at a glance

**51 tasks** grouped by the main resource needed for the stated check. These counts estimate the number of tasks. They do not measure percent complete. A small diagnostic and a large compiler change each count once.

| Area | M5 locally | Other inputs or tools | NVIDIA reference or engine | Two devices | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| U11 · Graphs | 7 | 0 | 0 | 0 | 7 |
| U07 · Attention | 5 | 1 | 0 | 0 | 6 |
| U03 · Extensions | 4 | 1 | 0 | 0 | 5 |
| U01 · CUDA C++ | 2 | 0 | 3 | 0 | 5 |
| U02 · Triton | 3 | 1 | 1 | 0 | 5 |
| U04 · CuPy | 3 | 1 | 1 | 0 | 5 |
| U17 · Binaries | 3 | 1 | 1 | 0 | 5 |
| U16 · Sharding | 1 | 0 | 0 | 4 | 5 |
| U12 · TensorRT | 1 | 0 | 3 | 0 | 4 |
| U15 · NCCL | 1 | 0 | 0 | 3 | 4 |
| **Total** | **30** | **5** | **9** | **7** | **51** |

The 30 local checks include the native-queue test on the verified PyTorch 2.14 build and two preparation tasks for blocked items. The five other inputs are compiler exports, a reference build, offline tools or upstream clarification. The two-device column includes tests with specific hardware requirements. See each task before arranging access.

## What remains after the RTX 4070 tests

**47 of 51 tasks are complete.** Two Macs are now available for U15.3 when both GPUs are free. The [M2 and 4070 results](benchmarks/field/two_devices/M2.md) cover two physical ranks from different GPU families. Broader compiler and runtime support remains [partial](CHECKLIST.md#partial-items).

The [latest verification](benchmarks/field/two_devices/README.md#verification-scope) repeated the live two-rank tests, extended the native Triton path to 68/68 and reran the Mac panels. The [upstream review](benchmarks/field/rtx/README.md#cupy-and-binary-execution) found no source correction for the pinned CuPy cases.

[Additional checks on the M5 and 4070](benchmarks/field/two_devices/README.md) covered 84 attention cases, 26 edited CuPy cases and 57 source replays per Mac build. The two physical ranks verified five staged operations and seven failure conditions. The [second-Mac runner](benchmarks/field/two_devices/ranks.py) also passed a single-M5 loopback. None of these checks supplies the missing upstream decisions or independent same-family GPUs.

| Task | Dependency | Remaining check |
| --- | --- | --- |
| U04.1 | Corrected upstream source or authoritative solver specification | Keep original cases 5 and 104 pinned. Validate a correction under a new ID. |
| U15.2 | Two NVIDIA GPUs with working multi-rank NCCL | Compare outputs, completion order and stream behavior. The laptop has one CUDA device. |
| U15.3 | A free window on both M5 and M2 | Run the ordered exchange with host staging, mixed precision, buffer reuse and fault checks. |
| U15.4 | Both pairs above | Compare mismatches, timeout handling, peer loss and cleanup. |

### Dependencies and cost

| Resource | What it unlocks | What remains outside that evidence |
| --- | --- | --- |
| Current M5 | Compiler changes, inference, accuracy, memory, rollback and failure tests | NVIDIA runtime behavior and independent GPU communication |
| Linux compiler environment | Fresh Triton exports and offline CUDA compilation where needed | Execution on NVIDIA hardware |
| Corrected upstream source or authoritative specification | A new valid CuPy solver fixture | The original pinned source remains defective |
| One compatible NVIDIA GPU with the matching software | CUDA, Triton, CuPy and binary references, TensorRT plans and plugin outputs | NCCL communication between physical GPUs |
| A second independent accelerator, for example another Mac | U16 transport, sharding, scaling and real peer-loss tests | NCCL-specific behavior |
| Two compatible NVIDIA GPUs | U15 NCCL references and an additional U16 configuration | A native Apple transport still needs its own validation |

**Small** means a bounded diagnostic, fixture or guard. **Medium** means a focused implementation with tests. **Large** means a subsystem change or a multi-device experiment. These are relative estimates. Hardware access and upstream response times are separate. Each box names where the work can be verified.

## U11 · Graph capture and replay — partial

[Mixed-length results](benchmarks/field/MIXED_REPLAY.md) cover 9,408 exact next-token score vectors. Serial replay remains the default. The [new tests](benchmarks/field/LOCAL30.md) cover guarded equal-length grouping and two unequal unpadded prefixes in one graph. Native event handoff passed 768 comparisons for pure fixed graphs. The [original MPSGraph compiler](benchmarks/field/TRANSFER.md#numerical-limits) has separate precision failures.

- [x] **U11.1 · Small · M5.** Group active rows by live length and compatible cache layout. Restore original output order. Test pauses, duplicates, dropped rows, replacements and rows at capacity against the current serial plan.
- [x] **U11.2 · Medium · M5.** Execute compatible rows together. Prove a single graph call processes multiple rows, compare every score and live cache against independent unpadded inference, and measure warmed tokens/s, latency and peak memory against serial runs. Keep serial execution when grouping changes arithmetic or loses speed.
- [x] **U11.3 · Large · M5.** Execute unequal active lengths in the same call. Test interior mask gaps with explicit positions, empty selections and mixed left/right padding. Verify masked cells cannot affect results or receive writes.
- [x] **U11.4 · Medium · M5.** Add sliding-window cache support. Exercise first eviction, multiple wraps, forks and failed appends. Match logical positions, keys, values and scores to a windowed reference.
- [x] **U11.5 · Medium · M5.** Reproduce the original compiler's four FP32 prompt failures and reduced-precision misses. Isolate the first divergent operation. Retain the FP64 normalization control and original tolerances. Report nonfinite eager controls separately.
- [x] **U11.6 · Large · M5 with native queues.** Extend async replay to declared writes, then isolated random generators. Test producer/consumer ordering, failed submissions, seed restoration and buffer lifetime under reuse. Detect accidental host fences.
- [x] **U11.7 · Large · M5 and CUDA.** [Ordered replay](benchmarks/field/GRAPH_LIFETIME.md) matched at 48/48 snapshots. [Event and pool traces](benchmarks/field/rtx/README.md#graph-lifetime) cover capture, overlapping views, reset and release. A CUDA pool without a surviving owner failed during recapture on this build.

## U07 · Fused attention — partial

The [200-layout panel](CHECKLIST.md#partial-items) passed. The previous full-fusion build missed [12 ViT cases](benchmarks/field/ATOMIC_REPLAY.md) and [two Pythia choices](benchmarks/field/COMPACT.md#pythia). The [current run](benchmarks/field/LOCAL30.md) passes all 280 conditional replays. The [follow-up](benchmarks/field/CLOSE6.md) matched all 8,820 FP32 Pythia choices under forced fusion across both builds, including exact logits and caches. The direct Metal path requires verified PyTorch 2.14 headers.

- [x] **U07.1 · Medium · M5.** Locate the first ViT divergence and correct the lowering. Pass all 280 full-fusion replays under the existing limits. Record which operations actually fused.
- [x] **U07.2 · Medium · M5.** Recover both Pythia choices under forced fusion. Check the same prefixes, logits, cache contents and independent generation. Keep automatic mode as a regression control.
- [x] **U07.3 · Medium · M5.** Add a new family of score reductions and discrete routing. Compare probabilities, selected indices, tie handling, fully masked rows and empty routes to an independent implementation.
- [x] **U07.4 · Large · M5.** Combine unfamiliar rotary position layouts with paged or windowed cache updates. Cover page boundaries, duplicate destinations, invalid metadata and unchanged storage after failure. Reuse U11.4 fixtures.
- [x] **U07.5 · Large · M5.** Extend compiled training to a new fused backward and higher derivative. Check seeded dropout, first and second derivatives against independent high-precision calculations. Prove the compiled path ran.
- [x] **U07.6 · Large · M5 plus compiler inputs.** Run previously unseen fused CUDA and Triton attention kernels from unchanged callers. Record compiler rejections separately from numerical failures and eager fallbacks. Feed unsupported operations into U01 and U02.

## U03 · C++ and CUDA extensions — partial

[Generated tensor wrappers](benchmarks/field/thousand/README.md) passed for 1,000 new workloads and 168 reserved cases on both M5 builds against the 4070. This exercises inline binding and launch semantics within the supported host subset.

[200 wrapper tests](benchmarks/field/README.md#extensions) passed. [Three upstream packages](benchmarks/field/CLOSE6.md) now exercise registered MPS operators or translated CUDA sources. The two geometry packages require their upstream CPU registration libraries. A package can still fail during configuration, native linking or object cleanup even when its kernel is supported.

- [x] **U03.1 · Small · M5.** Install fresh upstream projects using their original loaders. Save the first failure at configuration, preprocessing, compilation, import, dispatch or execution. Keep a separate held-out project for each selected fix.
- [x] **U03.2 · Medium · M5.** Resolve generated headers, nested macros and build flags across multiple sources. Compare the exported names, argument types and selected overloads with the original build manifest.
- [x] **U03.3 · Medium · M5.** Cover mutable outputs, views and optional arguments. Check aliases, strides, return identity and unchanged caller storage after exceptions.
- [x] **U03.4 · Large · M5.** Support one new class that owns device resources. Test repeated construction, sharing, destruction, failures and cleanup with live tensor views.
- [x] **U03.5 · Large · M5 and reference build.** Resolve a real native dependency and verify its calling convention and outputs. Distinguish translated host code, a replacement library and an unsupported NVIDIA-only dependency. Use U01.4 for cross-file device symbols.

## U01 · CUDA C++ source translation — partial

[The llm.c comparison](benchmarks/field/compiler_pair/README.md) passed 116/116 cases on each M5 build. These use original CUDA C++ entry bodies with supplied launchers, including cooperative groups, gradients, reductions and bounded math macros. General external SDK and linking support remains open.

[The CUDA C++ panel](benchmarks/field/thousand/README.md) adds 1,000 generated functions and 168 reserved cases. Explicit fused multiply-add now handles eligible single-use FP32 products. The stress check preserves both numerical exceptions against FP64.

[200 builds and a separate 200 numerical cases](benchmarks/field/README.md#cuda-panels) passed. General control flow, device linking and external device functions remain open.

- [x] **U01.1 · Small · M5.** Classify failures from unseen source projects by the first unsupported compiler operation. Preserve original launch arguments. Reduce one failure to a small test and retain the full caller for validation.
- [x] **U01.2 · Large · M5 plus NVIDIA reference.** Handle lanes that take different branches and later rejoin. Check partial warps, nested loops, active masks and legal synchronization. Reject unsafe barriers before writes. [Results](benchmarks/field/rtx/README.md#compiler-and-callers)
- [x] **U01.3 · Medium · M5 plus NVIDIA reference.** Extend atomic operations and ordering for one missing type or memory scope. Compare returned old values, final state and allowed outcomes under contention. [Results](benchmarks/field/rtx/README.md#compiler-and-callers)
- [x] **U01.4 · Large · M5.** Link device helpers across translation units. Resolve constants and symbols, then reject missing definitions, duplicate symbols and mismatched signatures.
- [x] **U01.5 · Large · M5 plus NVIDIA reference.** Implement the most frequent missing device-library call from U01.1. Compare edge values, rounding and exceptional cases, then rerun unchanged callers. List unresolved external SDK requirements. [Results](benchmarks/field/rtx/README.md#compiler-and-callers)

## U02 · Triton compilation — partial

[The TritonBench comparison](benchmarks/field/compiler_pair/README.md) passed 68/68 cases through bounded MPS tensor operations. The same 68 passed the native LLVM route, including eight four-warp forward and backward cases. In-place updates require isolated per-program spans. The compiler still needs broader JIT, synchronization and autotuning support.

[200 pointwise exports and 324 reductions](benchmarks/field/README.md#triton-reductions) passed. The [36 pipeline-copy tests](benchmarks/field/TRANSFERS.md#triton-copies) verified correctness. The [new GPU timeline](benchmarks/field/CLOSE6.md) shows overlap between batch copies and compute dispatches. In-kernel async copies remain synchronous.

- [x] **U02.1 · Medium · M5 and Linux exports.** Run an unseen decorated kernel through specialization, export and launch. Compare its original caller to a frozen export. Verify cache invalidation when constants, strides or dtypes change.
- [x] **U02.2 · Medium · M5.** Lower a new combination of tile layout, masked tail and loop-carried values. Test odd dimensions, transposes, empty tiles and guard regions around every output.
- [x] **U02.3 · Large · M5.** Test staged copies and barriers with changing inputs. Prove overlap with a GPU trace before reporting a pipeline speedup. Keep a serial correctness control.
- [x] **U02.4 · Medium · M5.** Expand autotuning policies. Isolate candidate writes, reject invalid configurations, restore mutated inputs and validate the winner against a reference after cache reuse.
- [x] **U02.5 · Large · M5 plus NVIDIA reference.** Translate a new target-specific operation or inline PTX family. Verify operand widths and outputs against the originating program. Share instruction semantics with U17 where possible. [Results](benchmarks/field/rtx/README.md#compiler-and-callers)

## U04 · CuPy and RawKernel — partial

[199/200 unedited builds with caller inputs](benchmarks/cupy/RESTORED.md) is a build count. Case 5 failed NVIDIA NVRTC on three targets. Case 104 compiles but attempts a negative array read. The edited 200/200 experiment stays separate.

- [ ] **U04.1 · Small · M5 and upstream.** Preserve case 5's compiler diagnostics and case 104's runtime rejection. Obtain a corrected upstream revision or authoritative solver specification. Test corrected versions under separate IDs. Keep the pinned score visible.
- [x] **U04.2 · Medium · M5.** Test CuPy array ownership and DLPack transfers across offsets, views, producer deletion and repeated consumption. Verify valid zero-copy aliases and reject stale or incompatible storage.
- [x] **U04.3 · Medium · M5.** Cross streams with borrowed buffers. Exercise producer events, early release, reuse and concurrent readers. Prove that no consumer reads incomplete data.
- [x] **U04.4 · Large · M5.** Extend module loading through U17. Test symbol selection, argument packing and dynamic shared memory through an unchanged CuPy caller. Count builds, launches and numerical passes separately.
- [x] **U04.5 · Large · NVIDIA reference.** Compare driver pointer attributes, external stream ownership and launch errors. Document which handles MetalPort can represent and reject incompatible foreign pointers. Native CUDA addresses cannot be treated as Metal allocations. [Results](benchmarks/field/rtx/README.md#cupy-and-binary-execution)

## U17 · PTX and CUDA binaries — partial

The [new SM89 panel](benchmarks/field/thousand/README.md) went from 0 to 1,000 matched PTX modules and 1,000 matched cubins for the same functions. A further 168 passed on their first attempt. The second input run matched CUDA throughout and left two FP64 exceptions.

[400 distinct kernels on 11 compiler targets](benchmarks/field/ARCHITECTURES.md) passed against CPU references on the M5. This is one corpus recompiled for different targets. The [device-function tests](benchmarks/field/SM89_FINAL.md) also distinguish ordinary execution from diagnostic probes. The [multi-entry loader](benchmarks/field/CLOSE6.md) passed 32 checks on linked and relocatable SM89 modules.

- [x] **U17.1 · Small · M5 and offline tools.** Freeze fresh PTX, standalone cubin and machine-only fatbin fixtures. Verify symbols, hashes and target metadata. Report the first unsupported instruction or loader failure by format.
- [x] **U17.2 · Medium · M5.** Of 147 originally diagnostic-only returns, ordinary inputs reached 36 more. [The conditional checks](benchmarks/field/RETURN_PANEL.md#which-guards-can-fire) account for the other 111, including ten masked transpose guards across all 67,108,864 permitted divisors. Execution coverage remains 148/259. The exclusions apply only within the stated caller and arithmetic bounds.
- [x] **U17.3 · Large · M5.** Add support for one new instruction family from U17.1. Test operand widths, predicates, addressing and result values. Require the binary-only run to work with embedded PTX absent.
- [x] **U17.4 · Large · M5.** Load a module with multiple entry points, shared constants and linked helpers. Verify relocations, parameter alignment, symbol selection and safe rejection of malformed inputs.
- [x] **U17.5 · Large · Compatible NVIDIA GPU.** Run identical supported images and arguments on actual hardware. Compare outputs, write boundaries, driver errors and device-side faults in isolated processes. Keep unmatched architectures listed as unverified. [Results](benchmarks/field/rtx/README.md#cupy-and-binary-execution)

## U16 · Distributed sharding — verified for the two-rank fixture

[Full DeepSeek-V3 generation](benchmarks/field/STREAMING.md) ran across two local ranks on one M5. [Local communication and recovery](benchmarks/field/TRANSFERS.md#local-gloo-ranks) cannot establish what happens when a physical peer disappears.

- [x] **U16.1 · Small · M5.** Package a repeatable small-model workload with a shard manifest, per-rank memory counters, reference logits and cache snapshots. Require unique ownership and account for deliberately replicated tensors.
- [x] **U16.2 · Medium · Two physical accelerators.** Start one rank per device. Verify device identities and disjoint checkpoint loading. Measure peak memory per rank and detect accidental full-model copies. [Results](benchmarks/field/rtx/README.md#physical-sharding)
- [x] **U16.3 · Medium · Two physical accelerators.** Run prompt processing and cached generation, then a routed expert workload. Compare per-step scores, token IDs, expert ownership and cache state with the single-device reference. [Results](benchmarks/field/rtx/README.md#physical-sharding)
- [x] **U16.4 · Large · Two physical accelerators.** Disconnect a real peer during loading, a collective and decoding. Require bounded failure, clean state and successful restart without stale messages. [Results](benchmarks/field/rtx/README.md#physical-sharding)
- [x] **U16.5 · Medium · Two physical accelerators.** Compare one versus two devices at the same model size, precision and prompt lengths. Report time to first token, generation speed, communication time and memory. Separate capacity gains from speed gains. [Results](benchmarks/field/rtx/README.md#physical-sharding)

The physical test used a small FP32 decoder with two experts and an explicit host relay. The 671B generation result is still limited to local ranks.

## U12 · TensorRT engines — blocked

[10/10 ONNX exports](benchmarks/field/INTERCHANGE_VIDEO.md) passed. A serialized TensorRT plan also contains runtime-specific choices. The paired test covered three real engines. The inspector omitted the projection weights. The original ONNX and reviewed plugin source are required on Metal.

- [x] **U12.1 · Small · M5.** Define a fixture with exact input bytes, tensor names, shapes, precision, optimization profiles, plugin versions and expected outputs. Validate the comparison tool with matching and deliberately changed ONNX outputs.
- [x] **U12.2 · Medium · NVIDIA GPU with TensorRT.** Build and execute one static engine and one dynamic engine. Save trusted plan hashes, environment versions, outputs at minimum, typical and maximum shapes, and out-of-range errors. [Results](benchmarks/field/rtx/README.md#tensorrt)
- [x] **U12.3 · Large · M5 with those fixtures.** Determine which plan operations and bindings can be recovered. Demonstrate one direct plan-to-Metal execution or document the first opaque dependency. Keep an ONNX re-export path separately labeled. [Results](benchmarks/field/rtx/README.md#tensorrt)
- [x] **U12.4 · Large · Plugin source or specification and NVIDIA reference.** Translate one plugin, compare output and workspace behavior, and reject unknown plugins explicitly. A closed plugin can remain blocked even after obtaining a GPU. [Results](benchmarks/field/rtx/README.md#tensorrt)

## U15 · Multi-GPU communication and NCCL — blocked

[233,472 local Gloo collectives and 72 recovery checks](benchmarks/field/TRANSFERS.md#local-gloo-ranks) exercised workers sharing one GPU. [M5 and 4070](benchmarks/field/rtx/README.md#physical-sharding) also exchanged 200 operations. This covers a mixed pair with explicit host transfers. The single-rank NCCL control cannot verify multi-rank communication.

- [x] **U15.1 · Small · M5.** Define identical rank inputs, operation order and error expectations for broadcast, all-reduce, all-gather, reduce-scatter and point-to-point exchange. Reuse the existing local harness.
- [ ] **U15.2 · Medium · Two NVIDIA GPUs with NCCL.** Capture outputs and completion ordering for each operation, including in-place buffers and concurrent streams. Save versions, topology and rank identities.
- [ ] **U15.3 · Large · Two independent Apple accelerators.** Run matching workloads through an Apple-compatible transport. Verify results and visibility before reusing buffers. Report CPU staging, copies and synchronization explicitly.
- [ ] **U15.4 · Large · Both environments.** Compare mismatched calls, timeouts, peer loss and cleanup in isolated workers. Name any unsupported behavior. A compatible transport can cover application semantics while native NCCL remains unavailable on Metal.

## How to record progress

1. Pin inputs, software versions and the reference result **before** changing a compiler or runtime. Reserve fresh upstream callers for the final check.
2. Keep build success, device execution, numerical agreement and speed as separate measurements. Record skips and fallback paths. For translation tests, keep source unchanged and implicit CPU fallback disabled.
3. For each completed box, link the original failure, change, regression test and independent rerun. Use the existing numerical thresholds. Preserve exact scores and live caches where the current decoder already matches.
4. Report progress by task ID and by unresolved dependencies. Keep the 33-item headline until a parent milestone meets its original scope. Any narrower product support contract should be agreed separately.
