# Dynamic decoding and trainable attention on Apple M5

A single exported graph can now handle a prompt and subsequent one-token updates with a changing cache position. In the [staged replay panel](../../evidence/field/decode.json), **all 31,800 next-token choices matched eager MPS**. With either native operation order or pointwise score fusion, all 15,492 replays also returned exactly equal logits, K/V buffers and any requested attention maps. Full fusion changed floating-point results.

**109 of 114 model configurations passed every numerical check.** The same model can appear under multiple settings and both builds. Three full-fusion runs missed the error threshold. Two more missed a separate comparison with uncached inference. See [numerical limits](#numerical-limits).

These are measurements on one M5 with 32 GB of shared memory and macOS 26.6.2. We used installed MetalPort 0.33 development wheels, PyTorch 2.9.1 with Transformers 4.57.3 and PyTorch 2.14.0 with Transformers 5.25.1. Implicit MPS CPU fallback was disabled. The graphs run through PyTorch FX on MPS. They still use Python dispatch, explicit host checks and synchronization.

See the [follow-up tests](CONTINUITY.md) for automatic score selection, failure recovery, seeded replay and second derivatives through relative-position tables. Numbers below describe the original panel.

## Dynamic caches

```python
from metalport.graph import capture_dynamic

with torch.inference_mode():
    graph = capture_dynamic(
        model.eval(), (ids, positions, mask, kv), shapes,
        mutable_inputs=(3,), fuse_attention="scores",
    )
    logits, *attention_maps = graph.replay(ids, positions, mask, kv)
```

The [decoder harness](cache_decode.py) shows a complete example. It supplies a packed cache to the original Transformers model, whose source and weights stay unchanged. Select an attention mode to match the model.

| `fuse_attention` | What runs |
| --- | --- |
| `False` (default) | Native PyTorch operations, including SDPA with the concrete replay shapes. |
| `"auto"` | Keep native SDPA and fuse eligible score operations. Graphs with no matches are valid. Check `graph.fusions` and `graph.native_sdpa_sites` for the two counts. |
| `"scores"` | Fuse scaling or selection with bias addition, or bias addition with FP32 widening. Keep native softmax and matrix multiplication. Requires a supported score expression. |
| `True` | Request the broader Metal fusion pass. Check the model against a reference before using this for sensitive outputs. |

The input position in `mutable_inputs` is zero-based. Each state tensor must have separate storage, be contiguous, start at offset zero and have gradients disabled. Other inputs, parameters and model buffers remain read-only.

- **Staged replay** clones state before running. When every write is a checked `index_copy_` on the same original axis and covers the same positions, a large cache can copy back just the changed span after success. Other cases retain the full copy. Replay also checks integer tensor subscripts, including negative offsets, before advanced reads and writes.
- **Journaled replay** requires exclusive access. Add `state_mode="journal"` for checked `index_copy_`, tensor-source `scatter_` and integer `index_put_` writes along one original axis per cache. Layers and batches can select different positions. The journal saves each affected interval before its first write, skips portions saved earlier, runs in place and restores the saved values on an execution error. Overlaps between successive operations are supported. Duplicate destinations within a single scatter retain the native operation’s limitations. A wide or unknown span can require backing up the full cache. Returned tensors sharing cache storage are copied. Other observers could see intermediate writes, so never share the cache during replay. Unsupported write patterns are rejected at capture.
- **Bounds checks** are reused only inside one invocation. A previous check must protect an equal or smaller extent, and the integer expression must be unchanged. Up to 64 one-dimensional indices may be read on the host to check the range. For larger or multidimensional journal updates the GPU reduces the indices to two bounds. On PyTorch 2.9, a proven consecutive write can use a slice copy. The 2.14 build retained native indexed writes after measurement.

Rollback covers ordinary replay errors. Neither mode guarantees recovery from a GPU or process failure. Tests include failed reads after writes, alias rejection, scattered patches, changes to counters, two mutable buffers and a successful replay after rollback.

The compiler follows selections, transposes, permutations and slices on other axes back to the original cache. Advanced writes use the last integer subscript for the interval. Negative indices wrap only after all coordinates pass their bounds checks. Slicing along the indexed axis, advanced writes with boolean masks, mixed update axes and arbitrary storage views still require staged replay.

The first journal failed on BLOOMZ. Export could generate a temporary mask updated in place or a position counter converted on the same device. The compiler now traces the temporary back to private storage. A conversion can return an alias, so a change to the source or the result invalidates the shared position check. [Regression tests](../../tests/test_decode.py) exercise both mutations.

The [rollback stress test](cache_rollback.py) couples overlapping cache writes to a score-fused attention call. It covers ten update lengths from 1 to 90, batches 1–4, both state modes, FP32, FP16 and BF16 on both builds. It alternates invalid first, second and third writes and invalid final reads, then retries with valid inputs. The view variant transposes keys and values before the first write and updates a permuted view through mixed positive and negative subscripts. Each individual write has unique destinations.

Across both layouts and builds, **9,600 invalid attempts left the cache unchanged**. All 9,600 following valid retries produced exactly the same output, attention map and cache as eager execution. The journal restored earlier writes 3,600 times. Other failures either preceded the first journaled write or used staged replay.

## Decoder coverage

The [six additional checkpoints](decode-lock.json) were Tiny StarCoder Python, BLOOMZ-560M, LLM-jp 3 150M, Qwen2-0.5B, Qwen3-0.6B-Base and GPT-2 Medium. The [returning group](transfer-lock.json) contained SmolLM-135M-Instruct, SmolLM2-360M-Instruct, Qwen2.5-Coder-0.5B-Instruct, Pythia-160M and 410M deduped, and DistilGPT2. This tests pretrained causal decoders, including multi-query, grouped-query and ALiBi attention. It does not establish compatibility with every CUDA extension that could be used to serve them.

| Panel across both builds | Replays | What was compared |
| --- | ---: | --- |
| Eight text prompts per checkpoint | 6,336 | Six new BF16 and six returning FP32 decoders, one prefill plus 32 incremental steps |
| Large buffers | 1,224 | Six FP32 models, 1,024 cache positions, batches 1–3, native operation order |
| Additional score fusion | 1,836 | Four FP16 and five FP32 decoders with changing batches and prompts |
| Native SDPA | 3,600 | Six FP32 decoders with native SDPA |
| Full fusion | 4,824 | Eleven SDPA decoders plus explicit attention in BLOOMZ |
| Uncached cross-check | 2,496 | Twelve FP32 models, eight prompts, one prefill plus 12 incremental steps |
| **Total** | **20,316** | **31,800 predictions including the last prompt position** |

We fed the eager model's choice into the next step to keep both inputs identical. All predictions agreed. Random valid token IDs exercised batch and length changes in the non-prompt panels. Cache capacity is an allocation size, not a prompt length. For each of the 114 configurations the harness rejected one invalid token and two invalid positions, checking that the cache stayed unchanged. This measures inference equivalence, with no task-accuracy claim.

## Numerical limits

The FP32 limit was 0.005% relative L2 error. The score-only and ordered panels also required tensor equality against cached eager MPS, including the FP16 and BF16 cases. The separate uncached comparison checks the final logit vector. Logit agreement alone does not establish equality of intermediate attention maps.

| Failing cross-check | PyTorch 2.9.1 | PyTorch 2.14.0 |
| --- | ---: | ---: |
| Fully fused SDPA on Pythia-160M vs cached eager | 0.00788% | 0.10889% |
| Fully fused SDPA on Qwen2.5-Coder vs cached eager | Passed | 0.01002% |
| Cached Pythia-410M vs uncached full-prefix evaluation | 0.00662% | 0.01049% |

The [upstream-only control](cache_reference.py) reproduced the Pythia-410M difference using the standard growing cache. Its worst deviations from uncached inference were 0.00677% and 0.01051%. All 104 decisions agreed per build across full-prefix evaluation, the growing cache and static capacities of 64, 128 and 256. The replayed static graph itself matched the static eager call exactly.

The [final journaled build](../../evidence/field/views.json) reproduced all five misses. Switching the two SDPA decoders to native operation order on identical inputs yielded exact cached outputs in **1,200/1,200 replays** across both builds. Pythia-410M matched cached eager MPS in all 208 replays of the separate uncached diagnostic. This is why full fusion remains opt-in for dynamic graphs.

Eight experimental changes to dot-product or value accumulation missed the Pythia-160M threshold. They were discarded. An earlier attempt to fuse the low-precision softmax and product also failed numerical checks. The shipped score-only path preserves native reduction order. We excluded Pythia-160M and 410M from FP16 performance claims because eager MPS itself produced nonfinite logits on the tested prompts.

## Learned attention scores

The fused backward kernel now differentiates indexed FP32, FP16 and BF16 score tensors, including parameters captured by a function or registered on a module. Each trainable binding gets its own derivative pass. Direct head, position and batch indices reduce along unused axes. Computed offsets, including repeated relative positions, accumulate contributions into the corresponding table entries. The softmax correction and each per-key derivative use the same reduction order, which also fixes spurious gradients when a row can select only one key.

The [pretrained layer panel](score_training.py) checks the original attention layer against a compiled score function with the same pretrained projections and learned table. It compares outputs and gradients for the input, table and Q/K/V projection weights. Dropout was disabled. This is a first-derivative test using random hidden states, without a training loop or checkpoint updates.

| [Checkpoint](score-lock.json) | Cases across both builds | Largest relative error | Largest table-gradient error |
| --- | ---: | ---: | ---: |
| FLAN-T5 Base | 280 | 0.00934% | 0.00643% |
| T5 Base | 280 | 0.00335% | 0.00324% |
| Swin Base | 2,688 | 0.00032% | 0.00011% |

Both T5 panels exercised the first encoder attention layer at five lengths from 7 through 251. Swin covered all 24 window-attention layers at two batch sizes. The original `0f647a2` package rejected the learned tables. The updated package passed all 3,248 checks on two seeds using a 0.05% relative L2 limit.

Each trainable table and the attention edge workspace are limited to 2²⁴ elements. The binding budget includes optional block metadata and index checks. Multiple contributions to a computed index can round in different orders. The implementation does not differentiate discrete routes, arbitrary mask code or cache mutations. Higher derivatives of the fused kernel remain open.

## Maximum-score gradients

The compiled backward pass now supports losses that consume the maximum score alongside the output and log-sum-exp. It counts keys tied at the saved maximum, splits the gradient equally as `torch.amax` does and assigns zero to fully masked rows. Recomputing a different maximum raises an error. The extra pass and one temporary scalar per row are used only for a nonzero upstream gradient of the maximum.

The [peak study](../../evidence/field/peaks.json) compares the initial derivative implementation (`2595c16`) with the refined one (`8d2a5ad`). A rounding difference can change which keys win. We used a compensated dot product and evaluated sine and cosine near their extrema with a reduced argument when training with auxiliary outputs. Both PyTorch builds gave these counts independently.

| Comparison on each build | Initial | Refined |
| --- | ---: | ---: |
| 75 trigonometric cases from the main sweep, CPU FP32 sine/cosine | 64/75 | 66/75 |
| Same cases, double sine/cosine rounded to FP32 | 64/75 | 75/75 |
| 240 held-out trigonometric cases, CPU FP32 sine/cosine | 188/240 | 202/240 |
| Same held-out cases, double sine/cosine rounded to FP32 | 188/240 | 240/240 |

The [paired test](peak_compare.py) held inputs, FP32 arguments, error limits and upstream derivatives fixed. The second reference evaluates the trigonometric function in double precision before rounding. Both use the same higher-precision dot-product reference. **Exact agreement with CPU FP32 remains open.** For each of the 47 remaining failures per build, the [diagnostic](peak_control.py) recorded the scores from the Metal forward pass. A difference of at most 5.97 × 10⁻⁸ among competing maxima changed which keys shared a gradient. When the CPU derivative used those same winners, all 47 passed. This diagnostic is separate from the independent scores above.

The [broader sweep](gradients.py) covered 1,300 configurations per build including the first 75 cases, dense and grouped heads, visibility masks, nonlinear score functions, FP32, FP16, BF16 and key lengths through 32,767. With the refined kernel, all 1,300 passed using the double trigonometric reference. Another 256 cases per build tested feature widths from 257 to 1,024 on the final wheel. All passed. The gradient gate accepts relative L2 or maximum absolute error below 0.00005 for FP32, 0.002 for FP16 and 0.012 for BF16.

Across both builds, 464 additional pretrained layer checks added a maximum-score term to the output loss on FLAN-T5, T5 and Swin. The reference computed that term directly from the original projections. All passed with worst relative L2 error below 0.0062%.

## Cache performance

The [isolated cache test](cache_commit.py) writes one token per layer using either supplied or computed positions. In the staged panel, checking equivalent index expressions once per replay reduced 24–64 checks to one. Across the eight cache layouts per build, the combined changes to guards, writes and commits made staged replay **4.06–12.59× faster than MetalPort `0f647a2`**. This isolates state updates. A decoder also spends time on projections, attention and other operations.

A second [paired panel](../../evidence/field/journal.json) compared the staged and journal modes of the same installed wheel. These times are milliseconds per synchronized step on the M5. Each entry is the mean of two medians, with test order reversed for the second run. Eager MPS ran alongside each mode, alternating which ran first. The eager column below uses the control paired with journal mode. All four control measurements for each workload are in the ledger.

| PyTorch | Workload | Eager MPS | Staged | Journal |
| --- | --- | ---: | ---: | ---: |
| 2.9.1 | 192 MiB cache, supplied positions | 30.77 | 4.14 | 1.17 |
| 2.9.1 | Pythia-410M | 72.74 | 34.60 | 27.77 |
| 2.9.1 | SmolLM-135M | 32.37 | 20.31 | 19.20 |
| 2.14.0 | 192 MiB cache, supplied positions | 0.28 | 3.96 | 0.69 |
| 2.14.0 | Pythia-410M | 17.36 | 25.52 | 18.05 |
| 2.14.0 | SmolLM-135M | 12.48 | 15.40 | 13.47 |

Journal mode reduced decoder latency versus staged replay by 5–29%. On PyTorch 2.14, eager MPS remained faster than either replay mode for both models. In particular, native indexed writes on 2.14 were already fast. Use journaling when the workload benefits from replay and the caller can guarantee exclusive access.

The cache test used 64 timed updates per run after warm-up. The FP32 pretrained decoder test used 48 timed steps per model and run, 16 each at batch sizes 1, 2 and 3. It included logits, attention maps, a packed 1,024-position cache and score-only fusion. Prefill, graph export, token selection and validation were excluded from the latency samples. All 816 decoder replays including prefill required exact output and cache agreement.

On the final wheel, the [journaled prompt panel](../../evidence/field/views.json) repeated all 6,336 prompt replays with exact agreement, including the requested attention maps. The 12-model prompt panel used the same pinned checkpoints and inputs as the staged panel. These repeats do not add more independent models.

For Qwen2-0.5B and Qwen2.5-Coder-0.5B-Instruct, we also increased the allocation to 4,096 positions. The largest packed FP32 cache was 288 MiB at batch size 3. All 108 replays returned identical logits, cache values and attention maps across both builds. All 216 predictions matched. The prompts were 9, 20 and 31 tokens with eight incremental steps each. Long-context quality remains untested here.

## Regression checks

The final wheel ran 929 tests per environment with no failures. PyTorch 2.9.1 skipped one test and 2.14.0 skipped 36. A separate rebuild using only tracked package files from `6369b6b` reproduced the same runtime digest. Each clean installation passed 16 focused cache and maximum-gradient tests, the [50 returned-map and update cases](VISIBLE.md) and the [50 routing cases](ROUTED.md).

## Reproduce the tests

The ledgers record different runtime hashes. The staged study used an intermediate build before journaling, identified by `c803dc689faa`. The paired cache study used `3238585`. The [view tests](../../evidence/field/views.json) used `6369b6b` and repeated the paired study’s correctness checks without retiming it. All used installed wheels with implicit MPS CPU fallback disabled. For an offline audit of the saved summaries, run these commands at the repository root. The audit checks saved counters and tolerances. Repeating the GPU experiments requires the models and both PyTorch environments.

```sh
python -m benchmarks.field.verify_decode
python -m benchmarks.field.verify_journal
python -m benchmarks.field.verify_journal --views
python -m benchmarks.field.verify_peaks
```

The command generator below prints the paired journal plan. Add `--views` for the later cache panel. Use `verify_decode` for the staged study or `verify_peaks` for the maximum-score study. For the latter select `2595c16` for peak10 and `8d2a5ad` for peak11, keeping the current benchmark scripts in both runs. Inspect the commands before running them. They download pinned model files and need substantial disk space. Keep the same result directory for both environments. The staged study requires switching to the baseline package for the two cache runs marked in the generated plan. When testing installed wheels from the source tree, put the selected wheel's installation directory ahead of the repository on `PYTHONPATH` and set `PYTHONSAFEPATH=1`.

```sh
python -m benchmarks.field.verify_journal --commands outputs/checks
python -m benchmarks.field.verify_journal --commands outputs/checks --alternate
```

The peak and full-fusion diagnostics deliberately preserve the original errors. Run all generated commands even if a diagnostic exits nonzero. Use a new output directory for each study, since the gradient sweep creates fresh files. After running both plans, combine their raw results into a separate file.

```sh
python -m benchmarks.field.verify_journal --combine outputs/checks --report outputs/checks/summary.json
```
