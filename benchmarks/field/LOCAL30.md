# MetalPort on M5 · 30 local compatibility tasks

[Plan](../../COMPATIBILITY_PLAN.md) · [Parent checklist](../../CHECKLIST.md) · [Machine-readable evidence](../../evidence/field/local30/) · [Recompute the checks](verify_local30.py)

> Historical run. See the [follow-up on all six open tasks](CLOSE6.md) for current results.

We exercised all 30 local tasks. **24 met their scoped checks, six have remaining work.** We also completed U17.1 with the offline CUDA tools. The broader checklist still has 23 verified milestones, eight partial and two blocked. A diagnostic succeeds when it reproduces and localizes an error. That leaves the underlying error open.

The tests used one Apple M5, macOS 26.6.2, PyTorch 2.9.1 with Transformers 4.57.3 and PyTorch 2.14.0 with Transformers 5.25.1. Implicit MPS CPU fallback was disabled. Explicit CPU references, input validation and Gloo staging are identified below. The [wheel and binary manifest](../../evidence/field/local30/manifest.json) records the tested source, checksums, install outcomes and skips.

| Packaged regression suite | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| PyTorch 2.9.1 | 1,293 | 6 | 0 |
| PyTorch 2.14.0 | 1,281 | 18 | 0 |

The final installed wheel uses source `c082421`. A focused suite of 38 tests also passed with five skips on 2.9.1 and none on 2.14.0. These tests overlap with the totals above. Experiments below span development snapshots. The [first wheel](../../evidence/field/local30/first-wheel.json) records the comparison build before the grouping guard. The evidence files named `isolated-*` are earlier development runs excluded from the table.

## U11 · Batching and capture

**U11.1 and U11.2** pass for the tested configurations. The scheduler groups live rows with compatible lengths, restores their original order and keeps paused rows intact. It checks capacity before updating, copies cache state on forks and rolls back failed groups. Equal-length batching is opt-in on the verified 2.14 build. Serial replay remains the default. The rejected 2.9.1 prototype matched only 12/48 Pythia and 4/48 SmolLM score vectors. Its [raw results](../../evidence/field/local30/291-windows.json) are retained.

Each [grouped run](local_batches.py) used BF16, four 40-token prefixes, 12 appended tokens per row, capacity 96, one warmup and three timed repeats. Throughput counts all four rows and excludes prefill, capture and reference checks. A batch step advances the four rows once. Each timed repeat used 48 serial graph calls or 12 grouped calls. It checks every score vector and live KV tensor against independent unpadded full inference. Reported memory is the maximum of samples after each warmup step, in MiB. It can miss temporary allocations within a step.

The columns compare serial replay → grouping requested. All 240 score vectors and every live cache matched for each setting.

| Checkpoint | Actual path when requested | Tokens/s | ms per four-row step | Sampled MiB | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| [Pythia-160M deduped](../../evidence/field/local30/guard-neo.json) | Grouped | 176.7 → 658.4 | 22.63 → 6.08 | 329.9 → 330.5 | 3.72× |
| [SmolLM2-360M-Instruct](../../evidence/field/local30/guard-smol.json) | Grouped | 78.5 → 261.4 | 50.93 → 15.30 | 718.4 → 717.8 | 3.33× |
| [Qwen2.5-Coder-0.5B-Instruct](../../evidence/field/local30/guard-coder.json) | Grouped | 71.0 → 249.6 | 56.32 → 16.02 | 982.4 → 982.2 | 3.51× |
| [Qwen3-0.6B](../../evidence/field/local30/guard-qwen3.json) | Serial | 59.2 → 59.2 | 67.61 → 67.52 | 1205.4 → 1204.4 | — |
| [Qwen3-0.6B-Base](../../evidence/field/local30/guard-q3.json) | Serial | 59.1 → 57.9 | 67.69 → 69.04 | 1205.4 → 1204.4 | — |

Before the guard, grouping matched zero of 48 score vectors and failed all 12 cache checks on both [Qwen3](../../evidence/field/local30/wheel-qwen3.json) and [Qwen3 Base](../../evidence/field/local30/wheel-q3.json). The scheduler keeps decoders with per-head normalization serial. For other eligible models it compares every row’s scores and live cache with independent single-row graph runs on the first packed step of each batch size. A mismatch discards the group and disables grouping. Inspect `plan.group_fallback` for the reason. Later steps skip this qualification. Validate the intended model, batch sizes and lengths before enabling it.

```python
import torch
from metalport.graph import capture_decoder

# net is an eval-mode BF16 Transformers decoder on MPS.
with torch.inference_mode():
    plan = capture_decoder(net, 96, max_batch=4, mixed_lengths=True, grouped=True)
    scores = plan.prefill(prompt_ids, attention_mask)
    scores = plan.step(next_ids, active_mask)
```

**U11.3** passes for two unequal active rows. Call `plan.capture_pairs()` once before stepping. The opt-in graph recomputes two unpadded prefixes with independent positions in one replay. It performs separate matrix operations for each prefix. Other layouts use the existing scheduler. `prefill_compact(ids, mask, positions)` accepts interior holes with zero-based contiguous positions on visible tokens. Invalid masked IDs, empty selections, untouched inactive cache slots, forks and failure recovery are covered by [regression tests](../../tests/test_mixed_replay.py). Pythia-160M and SmolLM2-360M each passed eight paired steps on each build, 64 exact score vectors overall. This path has no speed claim.

**U11.4 and U07.4** pass for the [sliding cache](../../metalport/window_cache.py). [Real decoder tests](window_decode.py) ran every layer of Pythia-410M and SmolLM2-360M with windows of three and seven. All 136 one-token steps matched an append-only control sliced to the same window, including positions, K/V tensors and logits. Both sides use the same model weights and attention window. The [separate rotary tests](../../tests/test_window_routes.py) use complex arithmetic as the reference, exercise split and interleaved pairs, forks, first eviction, repeated wraps and rejected updates. The real-model adapter receives already-rotated keys. A model trained for full attention must not be silently switched to windowed attention. This adapter is separate from the full-attention graph API.

**U11.5** passes as a diagnostic. The historical MPSGraph compiler still fails the original thresholds. All 1,024 Pythia-410M FP32 choices agreed, but four of 16 runs exceeded the relative logit error limit of 0.00005. Maximum errors were 0.00005631 and 0.00005299. The original smaller sweep passed 3/16 FP16 runs at 0.002 and 0/16 BF16 runs at 0.012. One FP16 Pythia-160M run on 2.9.1 had nonfinite eager logits. It is counted as failed and cannot establish a compiler-only failure.

[First-step traces](decoder_trace.py) retain the first unequal output among observed operations. Per prompt they compare an eager and a compiled call after identical prefill. These observations identify candidates for investigation. They do not establish that a single operation causes all later drift.

| Checkpoint and dtype | PyTorch 2.9.1 | PyTorch 2.14.0 |
| --- | --- | --- |
| Pythia-410M FP32 | Layer normalization | Scaled dot-product attention |
| Pythia-160M FP16 and BF16 | First linear projection | First linear projection |
| Qwen2.5-Coder-0.5B FP16 and BF16 | Power | Reciprocal square root |
| SmolLM2-360M and Qwen3-0.6B FP16 and BF16 | Power | Mean |

The FP64 normalization control is in the projection rows of the [2.9.1](../../evidence/field/local30/291-windows.json) and [2.14.0](../../evidence/field/local30/214-windows.json) results. The original [precision tests](decoder_replay.py) and their limits remain unchanged. The newer shape-aligned decoder has its [own results](CAUSAL_REPLAY.md).

**U11.6** passes on native 2.14 queues. [Asynchronous tests](../../tests/test_graph_async.py) cover explicit external writes, a graph-private generator, producer and consumer events, rapid reuse and injected submission failure. Rollback covers synchronous submission exceptions. The tests intercept global synchronization. They do not prove that every underlying driver operation is asynchronous.

**U11.7 remains open.** [Shared pools and nested tensor branches](../../tests/test_local_runtime.py) pass, including independent outputs, reset and final release. The graph bridge now accepts square and exposes `capture_in_pool`. Arbitrary device launch commands, driver callbacks, concurrent mutation of aliasing views and external stream capture still lack a general representation. CUDA-specific parity requires NVIDIA traces.

## U07 · Accuracy before speed

**U07.1** passes. The first measured ViT difference was in the attention product path. The [lowering](../../metalport/compiler/fuse_attention.py) recognizes an FP32 dot product with power-of-two scale and optional additive bias. A bounded `baddbmm` fuses that epilogue. Softmax and the value multiply remain separate ATen operations. This path materializes at most 1,048,576 scores. Larger and incompatible patterns keep their previous handling.

All **280/280** forced-mode replays passed the original tolerance across seven encoders, two input panels and both builds. The largest absolute error was 0.00002289. The 12 original ViT failures are resolved. The [2.9.1](../../evidence/field/local30/291-conditional.json) and [2.14.0](../../evidence/field/local30/214-conditional.json) records include mode, sites and runtime calls. Each ViT panel recorded 180 bounded products, including work before deliberate invalid-index failures. A forced-mode pass does not imply that one Metal shader covered the entire attention graph.

**U07.2 remains open.** [Paired-prefix and independent generation](cache_decode.py) used the original FP32 Pythia-160M seeds and a fresh seed of 494803. Independent mode feeds each decoder its own predictions.

| Original control | Old forced, same prefixes | Current forced, independent | Automatic, independent |
| --- | ---: | ---: | ---: |
| 2.9.1, seed 82398, capacity 128 | 1,094/1,095 | 1,095/1,095 | 1,095/1,095 |
| 2.14.0, seed 82218, capacity 256 | 374/375 | 371/375 | 375/375 |

The new 2.9.1 forced path matched logits and caches exactly. On 2.14, a hybrid recovered both token and error checks on the original seed, but five of eight fresh-seed trials exceeded the limit despite all 375 choices agreeing. We discarded that candidate. A changed token in independent generation can affect subsequent tokens. **Keep automatic routing for these decoders.** It matched logits and caches exactly on the original and fresh controls on both builds.

The [2.9.1](../../evidence/field/local30/291-generation.json) and [2.14.0](../../evidence/field/local30/214-generation.json) files retain per-trial results without timing arrays. Keys `old` and `auto` are the original controls. `dot` is a product experiment. `new` and `held` are the candidate and its fresh-seed run. `free` and `freeauto` use independent feedback. `safe` and `safeauto` use the fresh seed after candidate selection.

**U07.3 and U07.5** pass for [ranked scores and training attention](../../metalport/routed_scores.py). Stable top-k handles ties, empty routes, fully masked rows and log mass. An explicit FP32 training path compiles the softmax gradient to Metal and supplies a differentiable backward. [Tests](../../tests/test_window_routes.py) verify execution, seeded dropout, values and first and second derivatives against FP64. This is a bounded training operation, with a 16 MiB score limit.

## U03 and U01 · Upstream projects and source translation

**U03.1 remains open. U01.1 passes as a diagnostic.** Three pinned repositories were installed into isolated targets using their own setup files. For the two graph packages we requested their CUDA-only build so a CPU wheel could not hide an unavailable CUDA path. The [survey](project_survey.py) checks the revision and source digest, saves the original launch argument lists, and tests setup discovery, project translation and bare device parsing independently. A bare device parser lacks the project’s headers and bindings. See the [initial installation outcomes](../../evidence/field/local30/manifest.json).

| Source | First barrier | Result on this Mac |
| --- | --- | --- |
| [pytorch_spline_conv](https://github.com/rusty1s/pytorch_spline_conv/tree/b2360d5f271490c75f30e633e7da654fe6be0071) | CUDA_HOME during metadata generation | Dynamic setup remains unresolved. A target-specific symbol-version guard was reduced to a [rejection test](../../tests/test_local_compiler.py). |
| [pytorch_cluster](https://github.com/rusty1s/pytorch_cluster/tree/e9a855c284b45edcbf0282cf70ac09bee0ce4e49) | CUDA_HOME during metadata generation | The standalone radius unit includes a header above the authorized directory. Retain the caller and establish a valid project root before preprocessing. |
| [torchsort](https://github.com/teddykoker/torchsort/tree/dda8a1675580fa218c91ef21d68a8066fe528ed5) | Installer omitted CUDA without nvcc. The static setup reader rejected the optional factory. Project compilation first rejected std::abs. | The static factory now recognizes an optional CUDA sibling. It never executes the availability probe. The host ABI exposes device abs and exp. Registered device-table calls can use the translated module. |

The [torchsort test](upstream_sort.py) uses a CPU wheel with the original setup file placed at the isolated import root for discovery. It leaves the upstream Python and CUDA files unchanged. Each build passed 96/96 comparisons with the CPU extension at atol and rtol of 0.00001. The count includes 48 calls through soft rank and soft sort and 48 direct forward/backward extension calls. Mixed random and tied inputs ranged from 1×3 through 11×129. These are FP32 kernel comparisons. We did not run complete optimizer training. A second torchsort release used the same CUDA source. Independent held-out packages for the factory and dictionary route are still needed.

[Compiler regressions](../../tests/test_local_compiler.py) cover four more scoped checks.

| Task | What passed | Boundary |
| --- | --- | --- |
| U03.2 | Local generated .inc files, nested headers, CUDA flags, exported names, argument validation and typed overload selection | The include graph stays inside the project. |
| U03.3 | Optional arguments, offset and pitched outputs, stride and identity preservation, alias rejection and failure rollback | Two-dimensional nonoverlapping rows with unit inner stride. Raw pointers still require contiguity. |
| U03.4 | A class clones a device tensor, preserves the copy through source mutation and releases it on destruction. Independent output views outlive the object. | Tensor-owned resources only. Arbitrary C++ destructors remain outside this path. |
| U01.4 | Multi-unit LLVM linking in both input orders, immutable constant resolution, missing and duplicate definitions and type mismatches | Scalar read-only FP32 and i32 constants. Opaque LLVM pointer types cannot prove C++ pointee agreement. |

## U02 · Triton

[Offline exports](tiles/) used Triton 3.5.1 and [launched on MPS](local_kernels.py). Each build ran the following checks.

* **U02.2 passed.** Two-element i16 vectors, scratch loads and stores, two-source shuffles and bitcasts now support a transposed right operand with loop-carried accumulation. All 63 trials passed, including odd K, empty outputs, K=0 and guard words. Integer-valued FP16 inputs were compared exactly to CPU FP64 products.
* **U02.3 remains open.** Thirty additional launches used changed operands with two-stage and three-stage exports containing async-copy operations. CPU matrix products are the serial mathematical control. The one-stage version of the unmasked export hit unsupported assembly. A GPU timeline showing real copy/compute overlap is still required. This system has the Command Line Tools and no discoverable `xctrace`. No pipeline speedup is claimed.
* **U02.4 passed.** Four in-place input sizes, two valid tile widths and a rejected zero width. Scratch resets happen before each timed launch. Each original buffer advanced by one per user call, including 12 cache hits. Atomic mutation is still rejected.

## U04 and U17 · Ownership and binaries

**U04.2 and U04.3** passed for the tested ownership contracts. [DLPack and stream tests](../../tests/test_local_runtime.py) check same-device view aliases, explicit copies, consumed capsules and a producer released before two readers complete. Two native readers on the 2.14 build consumed 32 successive buffers using event handoffs. A local view can be borrowed without copying. Raw offset exports require an explicit copy. No external CUDA pointer or GPU-to-GPU transfer was involved.

**U04.4** passed for a [plain CuPy client](bitops/client.py). A two-entry module resolved an immutable u32 constant and a register helper. Each build counted one module compilation, two kernel compilations, eight shader builds across scratch sizes, eight dispatches and eight numerical checks. [Negative tests](../../tests/test_local_runtime.py) cover symbol collisions, a bad constant reference, malformed helpers, a swapped scalar and tensor, and insufficient shared memory with unchanged output.

**U17.1 and U17.3** passed for six fresh SM89 operations built offline with CUDA 12.6. The loader recovered one symbol named `unary` per fixture. Each machine-only fatbin unpacked to its standalone cubin byte for byte. The initial SASS failures were 0x7301 (BREV) and 0x7309 (POPC). Leading-zero count was already supported. The translator now handles register bit reversal and population count. The assembler decomposes 64-bit inputs into 32-bit operations. Each build passed 108 comparisons across PTX, cubin and machine-only fatbin, including sign bits, zeros, inactive lanes and guarded stores.

**U17.2 remains open.** Additional ordinary inputs reached **113/259** return sites cumulatively. Both builds reached the new site in reserve image 87 at byte offset 1856. Four seed pairs exercised 45 images, 368 unmodified numerical launches per build and separate [return probes](return_inputs.py) for all 147 prior gaps. The instrumented probe only detects a taken return. It does not force its branch. The previous [diagnostic coverage](SM89_FINAL.md) remains 259/259. There are 146 diagnostic-only sites and zero proven unreachable sites.

**U17.4 remains open.** [The shared PTX fixture](bitops/linked.ptx) assembles offline. The MetalPort reader binds module-level constants and pure register helpers, including a pointer, scalar and pointer argument sequence. The [offline ABI check](module_abi.py) verified both entries at byte offsets 0, 8 and 16 with sizes 8, 4 and 8. It checked 11 text relocations in the relocatable file and rejected deliberately altered argument and instruction offsets. Both [binary images](../../evidence/field/local30/abi.json) still fail safely with `Unexpected CUDA 12.6 ELF layout`. Multi-entry loader execution and driver argument packing remain open.

## U16, U12 and U15 · External test preparation

**U16.1** passed. A deterministic two-head attention decoder ran in two processes on the same M5. Each worker owned a distinct QKV and output head, with a deliberately replicated embedding. Unique weights occupied 5,632 bytes plus 1,536 replicated bytes. The full CPU oracle is separate. Each of nine steps retained reference logits, live K/V bytes, current MPS allocation and driver allocation. Reports include process peak RSS. [Results for 2.9.1](../../evidence/field/local30/291-ranks.json) and [2.14.0](../../evidence/field/local30/214-ranks.json) include the ownership manifest.

**U12.1** passed. The [portable fixture](../../evidence/field/local30/engine.json) contains an ONNX model, input and output bytes, tensor metadata, FP32 precision, profiles for 1, 4 and 9 rows and an empty plugin list. ONNX Runtime on CPU agreed with an independent projection and rejected one-ULP changes through the comparison tool. Serialized TensorRT execution and plugin behavior are untested.

**U15.1** passed. [The rank harness](rank_contract.py) checks broadcast, all-reduce, all-gather, reduce-scatter and a host-staged point-to-point exchange in a fixed order, including four invalid collectives and one invalid peer preflight. It also repeats the existing exchange checks. This is Gloo on one physical GPU. Multi-device transport, NCCL and recovery after an actual peer failure remain unverified.

## Reproducing the results

From the repository root, use Python 3.11 or newer with assertions enabled. The first command checks the saved records with the standard library. It verifies recorded counts and compares digests, timings, cache results and rejected controls. It does not rerun inference.

```sh
python -m benchmarks.field.verify_local30
```

For fresh runs install the matching MetalPort, PyTorch and Transformers versions on an MPS Mac. Supply local checkpoint directories under `$ROOT` named by the keys in [transfer-lock](transfer-lock.json) and [decode-lock](decode-lock.json), including weights, tokenizer and config. Use [routing-lock](routing-lock.json) for `$VISION`. Use fresh output names. Run equal-length grouping on PyTorch 2.14.0 only. Substitute `smol`, `coder`, `qwen3` and `q3` for `neo` in the grouping test.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
OUT=$(mktemp -d)
python -m benchmarks.field.local_batches "$ROOT" neo "$OUT/group.json"
python -m benchmarks.field.local_batches "$ROOT" neo "$OUT/pair.json" --pairs
python -m benchmarks.field.window_decode "$ROOT/pythia" "$OUT/window.json"
python -m benchmarks.field.decoder_trace "$ROOT/pythia" "$OUT/trace.json"
python -m benchmarks.field.conditional "$VISION" "$OUT/original.json" --full
python -m benchmarks.field.conditional "$VISION" "$OUT/boundary.json" --full --boundary
python -m benchmarks.field.linked_client "$OUT/client.json"
python -m benchmarks.field.rank_contract "$OUT/ranks.json"
python -m benchmarks.field.engine_contract "$OUT/engine.json"
```

* For the independent generation comparison use [cache_decode](cache_decode.py) with `--independent` and the seeds and capacities above. See [the original panel](COMPACT.md) for background. The engine fixture requires ONNX and ONNX Runtime. The rank fixture requires Gloo.
* For upstream tests, check out the revisions in [project_survey](project_survey.py) under `$SRC`. Run `python -m benchmarks.field.project_survey "$SRC" "$OUT/projects.json"`. In a disposable environment with build dependencies installed, run `python -m pip install --no-index --no-build-isolation --no-deps --target "$OUT/inst" "$SRC/torchsort"`. Copy its original setup.py into that target for discovery. Run `python -m benchmarks.field.upstream_sort "$OUT/inst" "$OUT/sort.json"`. The [return sweep](return_inputs.py) needs the earlier SM89 corpus under `.cache/binary`.
* For offline exports, copy the contents of [bitops](bitops/) and [tiles](tiles/) and [triton_export.py](../../metalport/compiler/triton_export.py) into one scratch directory on Linux. With CUDA 12.6 and Triton 3.5.1 run `sh build.sh`, `python stages.py`, `python tail.py` and `python increment.py` there. For the ABI fixture run the following in that same directory.

```sh
ptxas -arch=sm_89 -o linked.cubin linked.ptx
ptxas -c -arch=sm_89 -o relocatable.cubin linked.ptx
cuobjdump -elf linked.cubin >linked.elf
cuobjdump -elf relocatable.cubin >relocatable.elf
```

Copy the directory to `$EXPORTS` on the Mac and run from the repository root.

```sh
python -m benchmarks.field.module_abi "$EXPORTS" "$OUT/abi.json"
for mode in bits tiles tune
do
    python -m benchmarks.field.local_kernels "$EXPORTS" "$OUT/$mode.json" "$mode"
done
```
