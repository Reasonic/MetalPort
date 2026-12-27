# Testing dense projection layouts on Apple M5

[Measurements](../evidence/engine/projection-search.json) · [Prior paired Q8 results](SHARED_PROJECTIONS.md) · [Component profile](COMPONENT_PROFILE.md)

**Keep the default unchanged.** We screened 106 layouts and schedules, then combined the most promising operations without persistent weight copies. The isolated improvements did not produce a qualifying end-to-end speedup.

## What we tried

The [largest measured dense projection](COMPONENT_PROFILE.md) reads 2,048 input features and produces 12,288 outputs. Its Q5_K blocks contain 256 weights in 176 bytes each. A single matrix occupies 16.5 MiB. Thirty matrices at that size add 495 MiB if we keep a second layout available.

* **Verification packing** separates each block into a 16-byte header, 32 bytes of high bits and 128 bytes of low bits. The [layout builder](../validation/gguf/build_q5_planes.py) varies how many consecutive low-bit bytes stay together and how the GPU groups output rows and token pairs. All original bits remain available. The first prototype accidentally reduced the number of workgroups when indicating packed data. The hash check failed. The corrected implementation uses the draft limit for positive values only. All reported results use the corrected dispatch.
* **One layout across operations** lets the prompt tensor kernel and verification shader read the same prepared Metal buffer. The [joint builder](../validation/gguf/build_q5_joint_layout.py) tests three segment widths, two block orders, four threadgroup strides and three mappings of work to GPU threads. All variants leave the original GGUF unchanged. A worker prepares eligible immutable matrices on demand with a 64 MiB per-matrix limit and a 768 MiB total payload limit. The buffer owner releases the copies. Original weights remain available on misses. The extra allocations count against unified memory.
* **Mixed-format scheduling** joins two adjacent Q5_K or Q6_K products that read the very same activation. Each SIMD group computes an independent set of rows and columns. The two products share a dispatch and activation binding. They still have distinct weight reads, accumulators and outputs. [Four schedules](../validation/gguf/build_mixed_projection.py) test job order and group size. The planner checks matrix strides, precision, dimensions, aliasing and live outputs.
* **Combined scheduling without extra copies** joins the selected mixed schedule, Q8 input sharing, reordered Q5 verification reads and padded prompt tiles for large grids. It uses the original GGUF weights. The existing engine remains the control.

The experimental builders select by data type, shape, input identity and operation properties. The model-specific Qwen4 prediction head stays in its plugin. These experiments address the pinned b13044 GGUF backend on a 10-core M5 with 32 GB. They do not establish performance on other Metal devices or other backends.

## Isolated measurements

Times include synchronization for each probe graph. Weight preparation happens during warmup. Ratios use the geometric mean of candidate time divided by the control time for each scored shape. The percentage saved is one minus this ratio. Shaders must match every FP32 output hash, including the outputs on ineligible and boundary cases.

| Experiment | Variants | Result |
| --- | ---: | --- |
| Q5 verification layout | 30 | The best packed schedule saved 9.57% across eight shapes. Reordering lanes without packing saved 13.64% in the same comparison. |
| Q5 prompt and verification layout | 72 | The best prompt screen saved 0.25%. Retesting the ten finalists gave a best combined saving of 2.01% across the selected prompt and verification shapes. |
| Q5/Q6 mixed dispatch | 4 | Alternating jobs saved 1.77% across five shapes. Fallback checks covered three columns, an uneven tail and independent inputs. |

The 30 verification trials used groups of six with a fresh control and a scheduling-only comparator. The 72 prompt trials used groups of nine with a fresh control and a padded-tile comparator. Each screen ran four rounds with alternating order. The ten prompt finalists ran six rounds on both prompt suites and both verification suites. The mixed runs used six rounds. Selection and timings share some shapes, so these are exploratory measurements. [The scoring code](../validation/gguf/projection_search.py) records which shapes contribute to each ranking.

The winning joint layout grouped 128 low-bit bytes, arranged weights by input block then output row, and used a 96-element stride. Its initial prompt shapes took 1.26% more time on retest. It saved 0.08% on independent prompt shapes and 4.54% and 8.15% on the two verification suites. The latter two figures include all four scoring shapes per suite. The combined ranking uses three verification shapes per suite plus seven prompt shapes. Small differences are sensitive to run order and clocks.

## Smaller models

Qwen2.5 1.5B Q5_K_M, Qwen3.5 0.8B and SmolLM2 360M ran code and copy tasks with five alternating pairs per case. The setup requires stock tokens and text, direct retained-score agreement, matching proposal work and no cached prompt tokens. Each variant also runs structured, multilingual and code checks with direct, lookup and incompatible-plugin fallback modes.

Separate traced requests used repeated token IDs to exercise lookup verification. The mixed build dispatched 672 pairs on Qwen2.5, including 168 Q5/Q6 pairs. The Q5 layouts and mixed kernel are expected to fall back on models without eligible weights. The previous Q8 tests had no qualifying pairs on that Qwen2.5 file.

## Long requests

Qwen4-35B-A3B UD-IQ4_XS uses depth-three MTP, a 65,536-row draft shortlist, replay and the full target vocabulary. Each fresh worker generates 1,024 greedy tokens. Reported wall time excludes model loading and includes first-use weight preparation. We check the generated IDs, text, full retained FP32 vocabulary score hashes, batch boundaries, prompt cache use, proposal counts, rejection counts and verification widths. These checks establish agreement on the tested inputs. They do not prove equivalence for every model or sampling strategy.

### Comparing preparation strategies

All 44 completed long requests across the two comparisons matched the reference tokens, text and retained FP32 scores. These measurements cover 45,056 generated tokens on two fixed prompts.

Four complete rounds rotated the order of the four builds, reversed the order for the other length and alternated the starting task. A renderer restart interrupted a 32K round. We discarded its partial results and restarted that length. The guard stops an active benchmark when it detects rendering. Other system load and clock changes remain possible.

Each rate and wall time is the median of the runs for that build. Saved time is the median of the **within-round** percentage savings versus the control. MAD is the median absolute deviation of those savings in percentage points. A ratio of two medians can differ in magnitude or sign from the median of the paired ratios.

| Request | Build | Prompt tok/s | Generated tok/s | Wall time | Paired time saved | MAD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 16K orders | Control | 864.2 | 57.87 | 36.74 s | — | — |
| 16K orders | Reordered lanes | 871.5 | 57.96 | 36.45 s | +0.18% | 1.31 |
| 16K orders | Verification pack | 868.3 | 57.31 | 36.72 s | −0.49% | 0.80 |
| 16K orders | Shared pack | 869.5 | 56.73 | 36.88 s | −0.69% | 1.60 |
| 32K code | Control | 816.5 | 46.67 | 62.29 s | — | — |
| 32K code | Reordered lanes | 785.1 | 46.71 | 64.35 s | −2.10% | 2.81 |
| 32K code | Verification pack | 827.8 | 46.08 | 61.88 s | +1.04% | 0.13 |
| 32K code | Shared pack | 822.5 | 45.51 | 62.26 s | −0.91% | 3.01 |

The verification pack used an extra 495 MiB on the short Qwen4 audit. The shared pack used 501.875 MiB. Reordered lanes used the original weights. None of the approaches met the time-saving threshold. Verification-only changes do not directly speed up prompt processing.

### Combining schedules with the original weights

The combined build passed six isolated suites. Independent Q5 verification batches saved 8.3–18.5% and Q8 paired batches saved 6.0–31.5%. Unequal mixed projections saved 8.1%, while the mixed scheduler's equal-width Q5 gate case took 4.7% longer. Timing individual dispatches was noisy, including large swings on unchanged fallback shapes. The traced Qwen4 workload used the Q8 paired kernel 2,150 times. Complete requests are the deciding measurement.


| Task | Complete pairs | Build | Prompt tok/s | Generated tok/s | Wall time | Paired time saved | MAD |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16K orders | 3 | Control | 863.8 | 57.38 | 36.61 s | — | — |
| 16K orders | 3 | Combined | 882.2 | 58.09 | 36.22 s | +1.19% | 0.14 |
| 32K code | 3 | Control | 819.6 | 46.70 | 62.16 s | — | — |
| 32K code | 3 | Combined | 826.0 | 46.69 | 61.59 s | +0.30% | 0.61 |

Only complete pairs contribute to this table. The first combined 16K attempt failed during graph execution. Its fresh-worker retry passed. Metal reported insufficient memory during a 32K attempt at position 18,432. A background Blender job was present. We extended the local benchmark guard, waited until Blender exited and wired memory fell, then resumed in a new process. The completed retries matched the reference. The first 16K pair spans a retry, so treat these results as exploratory. The engine now surfaces the specific Metal memory error when it appears in the worker log.

Across the three smaller models, all 24 copy and code comparisons for the four experimental builds fell between −0.88% and +1.20% median paired time saved. No comparison cleared the release gate. The combined schedule is the most promising way to avoid extra weight copies, but it needs more paired runs under stable load.

**Decision.** Keep the default unchanged. The timing gate requires five or more pairs, at least 3% median savings, a majority of wins and savings greater than twice the paired MAD. Verification alone still takes roughly 15 seconds on 16K and 19 seconds on 32K. At 90 generated tokens/s, all 1,023 tokens after the first must fit into 11.37 seconds including drafting, verification, rollback and selection. Prompt processing at 1,600 tokens/s would require 10.24 and 20.48 seconds respectively. Faster copies cannot close either gap.

## Can exact sparsity or preprocessing eliminate the bottleneck?

The [CPU scanner](../validation/gguf/projection_redundancy.py) inspected all 1,033 two-dimensional Q5_K, Q6_K and Q8_0 tensors up to 64 MiB across the four models. This includes some non-projection weights. It counts exact duplicate byte sequences within a matrix, after their first occurrence. Zeros are measured after dequantization. Counts can overlap. No layer is skipped by the engine.

| Model | Matrices | All-zero rows | Duplicate rows | All-zero blocks | Duplicate blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 | 426 | 3 | 0 | 318 | 0 |
| Qwen2.5 | 196 | 0 | 0 | 0 | 0 |
| Qwen3.5 | 186 | 14 | 13 | 448 | 447 |
| SmolLM2 | 225 | 0 | 10 | 0 | 387 |

The 30 Qwen4 Q5_K matrices at 2,048 → 12,288 contain 754,974,720 scalar weights. Only 29,875 were exactly zero. None of the 368,640 rows or 2,949,120 blocks were entirely zero or duplicated in their own matrix. Removing zero rows or sharing identical compressed blocks would save no projection work here. The scan makes no claim about approximate similarity or other encodings of equivalent weights. A separate CPU round-trip check reconstructed all 30 matrices under five low-bit segment widths and both block orders. All 300 reconstructions matched byte for byte. Another 560 reconstructions of 56 Qwen2.5 matrices at 1,536 → 8,960 also matched.

A [standalone CPU benchmark](../validation/gguf/pack_order.cpp) tested eight copy orders across five matrix sizes and both finalist layouts. Each of 1,280 timed copies matched an independent byte reference. For the largest shape, the existing flat input order took 0.637 ms for the joint layout and 1.170 ms for verification-only packing. A nested row loop lowered the latter to 1.105 ms. Even across 30 matrices the implied saving is about 2 ms. These are warm synthetic copies into allocated memory, excluding mapping, page faults, Metal allocation and model loading. They were measured during background activity. A repeat with AddressSanitizer and UndefinedBehaviorSanitizer passed all 1,280 copy checks. No CPU copy change was enabled.

## Reproduce

Set the same b13044 source, release, model and fixture paths as in [the shared projection tests](SHARED_PROJECTIONS.md#reproduce). Use a separate empty work directory. The full search builds many isolated libraries, so allow extra disk space.

```sh
python -m validation.gguf.build_q5_planes --source "$src" --release "$release" --out "$work/planes"
python -m validation.gguf.projection_search planes "$work/planes" "$work/plane-results"
python -m validation.gguf.build_q5_joint_layout --source "$src" --release "$release" --out "$work/joint"
python -m validation.gguf.projection_search joint "$work/joint" "$work/joint-results"
python -m validation.gguf.build_mixed_projection --source "$src" --release "$release" --out "$work/mixed"
python -m validation.gguf.projection_search mixed "$work/mixed" "$work/mixed-results"
```

For a smaller reproduction, build only the selected engine variants. Use a fresh output path per run.

```sh
for mode in q6-q8 q5-lanes packed-q5 joint-q5 mixed-56 combined-projections
do
  python -m validation.gguf.build_engine --source "$src" --release "$release" \
    --plugin qwen4-mtp --verification "$mode" --out "$work/$mode"
done
python -m validation.gguf.audit_shared --model "$small_model" --root "$work/q6-q8" \
  --root "$work/mixed-56" --root "$work/combined-projections" --output "$work/check-small.json"
python -m validation.gguf.engine_fixture --model "$model" --folder "$orders" \
  --backend "$work/joint-q5" --gold evidence/qwen4/verification-logits.json \
  --predictor mtp --plugin qwen4-mtp --depth 3 --draft-rows 65536 --replay \
  --output "$work/orders-joint.json"
```

Repeat the fixture for each build and for the code prompt. The evidence uses a shared worker and llama runtime with only the Metal library changed. Use [compare_joint](../validation/gguf/compare_joint.py) to isolate two builds and [compare_verifiers](../validation/gguf/compare_verifiers.py) for small models that fit twice. The archived rows include the library hashes and actual run order.

To reproduce the CPU checks, use the pinned source's Python GGUF reader and pass all shards of one model in order. The eight CPU methods are flat input order, nested row order, nested input-block order and row groups of 8, 16, 32, 64 and 128. Fields are input width, rows, segment bytes, transposed flag, round, method index and milliseconds.

```sh
PYTHONPATH="$src/gguf-py:." python -m validation.gguf.projection_redundancy \
  "$shard1" "$shard2" --output "$work/weight-counts.json"
PYTHONPATH="$src/gguf-py:." python -m validation.gguf.roundtrip_q5 "$shard1" 2048 12288
clang++ -O3 -std=c++17 validation/gguf/pack_order.cpp -o "$work/pack-order"
"$work/pack-order" > "$work/packing.txt"
```
