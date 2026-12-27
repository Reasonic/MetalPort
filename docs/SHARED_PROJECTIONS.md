# Removing repeated dense projection work

[Follow-up Q5 and mixed-format results](PROJECTION_SEARCH.md) · [Joint profile](COMPONENT_PROFILE.md) · [Weight staging](DENSE_PANELS.md) · [Measurements](../evidence/engine/shared-projections.json)

**The two-row kernel reduced batch time by 5.9% to 31.3%.** No complete-request comparison demonstrated a repeatable win. All four approaches remain opt-in. On Qwen4, just one small shape qualified for pairing in the trace.

## What actually repeats?

The diagnostic graph pass counts live matrix products that read the very same activation tensor as an earlier product. It tracks tensor identity inside one graph only. A second opportunity arises when the draft model rebuilds a row that already used the correct target state.

| Model | Dense products | Repeated input | Adjacent repeated input | Equal-width Q8_0 candidates on four-token steps |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | 11,815 | 4,371 | 2,324 | 849 |
| Qwen2.5 1.5B | 1,773 | 756 | 756 | 0 |
| Qwen3.5 0.8B | 1,866 | 899 | 539 | 239 |
| SmolLM2 360M | 2,025 | 864 | 864 | 448 |

Counts are for the traced requests, including repeated evaluations of the same graph. The Qwen4 request used 4,096 prompt IDs and the MTP plugin. Each smaller model used 1,024 repeated token IDs and lookup proposals. Each requested 32 greedy outputs. A candidate is a pair of adjacent nonempty operations with matching input identity, Q8_0 weights and equal output widths of at least 32. Pairs can overlap. The runtime imposes additional checks. Shared inputs still require two products when weights differ.

## Four experiments

1. **Share the input.** The [paired shader](../validation/gguf/shared_q8.metal) reads an activation segment once for two adjacent Q8_0 products. Each output has independent accumulators and the original two reductions. Both outputs remain live. The [fusion check](../validation/gguf/build_shared_projection.py) requires an identical activation object, compatible dimensions, contiguous matrices, default precision, unscaled operands, disjoint writes and an actual four- or eight-output verification graph. One- and two-row variants test the balance between parallelism and input reuse.
2. **Prepare compressed weights at load time.** The [optional loader](../validation/gguf/build_weight_planes.py) copies each eligible Q8_0 matrix into two contiguous regions. A 34-byte block keeps all 32 integer bytes and both bytes of its FP16 scale. No quantizer runs. The source GGUF remains intact for other operations. The worker limits copies to 4 MiB per matrix and 128 MiB of payload overall. Allocation overhead is additional. The index belongs to the mapped Metal buffer and assumes immutable weights for the worker lifetime. A missing copy on either side falls back to ordinary execution.
3. **Plan the graph once.** The [graph planner](../validation/gguf/build_projection_plan.py) determines target output width and draft-row limits before Metal divides a graph into command buffers. Encoders share the result. A precomputed index of fusion candidates preserves the original order within each operation type. The planner rechecks the live graph on every submission, including aliasing and fusion constraints. No tensor address is cached across graphs.
4. **Reuse the verified draft prefix.** In the [Qwen4 plugin](../metalport/gguf/qwen4_mtp.h), the first proposal consumes the last confirmed token and preceding target hidden state. The optional path retains that one input row, discards later speculative rows and rebuilds the remaining committed rows using target hidden states. A rejected first guess still leaves the input token valid. The plugin checks position and token identity and falls back to replay on mismatch. Target verification, rollback and vocabulary scoring are unchanged. This optimization depends on that plugin's state semantics.

## Graph planning and draft reuse

Three fresh short requests used 4,096, 1,024 and 512 input tokens and generated 128 tokens apiece. Diagnostic counters recorded 163 retained rows. The plugin skipped the whole draft replay on 70 one-token commits. It skipped just the first row on 26 two-token, 17 three-token and 50 four-token commits. All three builds returned matching token IDs, text, retained FP32 score hashes and proposal counts.

The long comparison used Qwen4-35B-A3B UD-IQ4_XS on the 10-core M5 with 32 GB and llama.cpp b13044. All builds used the same executable, MTP depth three, 65,536 draft rows, replay enabled, fresh prompts, zero prefix reuse and 1,024 greedy outputs. Control was `q6-q8`. Orders ran in table order. Code ran in reverse order. Each row represents one request with score auditing and excludes model loading. Replay time includes draft history updates during prompt processing.

| Request | Build | Prompt tokens/s | Generated tokens/s | Replay | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| 16K orders | Control | 867.6 | 58.17 | 774 ms | 36.48 s |
| 16K orders | Graph plan | 856.5 | 57.11 | 744 ms | 37.05 s |
| 16K orders | Graph plan and retain first | 855.6 | 55.45 | 697 ms | 37.60 s |
| 32K code | Control | 813.7 | 46.38 | 1,601 ms | 62.33 s |
| 32K code | Graph plan | 805.2 | 46.89 | 1,685 ms | 62.52 s |
| 32K code | Graph plan and retain first | 801.9 | 46.66 | 1,688 ms | 62.79 s |

The 16K replay saving did not carry over to the 32K task. The target model still spent over 15 seconds on verification alone for each request. At 90 generated tokens/s the 1,023 tokens after the first would have to fit in 11.37 seconds including draft work. Reducing draft replay alone cannot reach that target.

## How much faster is the paired operation?

These are [batches of independent pairs](../validation/gguf/verify_batch_probe.cpp) with one synchronization per graph. Each pair shares its input and writes two distinct outputs. Times are medians in milliseconds over four rounds in alternating order. Each round took the median of 41 measurements after eight warmups. The baseline uses the graph planner without the paired shader. The last column compares the two-row shader reading ordinary GGUF weights with that baseline.

| Inputs → outputs × tokens | Pairs | Plan | One row | Two rows | Packed one row | Packed two rows | Two-row time saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 → 512 × 4 | 32 | 0.902 | 0.811 | 0.794 | 0.788 | 0.812 | 12.0% |
| 1,024 → 3,584 × 4 | 12 | 0.979 | 0.980 | 0.911 | 0.960 | 0.988 | 7.0% |
| 960 → 320 × 4 | 64 | 0.769 | 0.583 | 0.528 | 0.610 | 0.593 | 31.3% |
| 1,536 → 768 × 8 | 32 | 1.333 | 1.496 | 1.124 | 1.434 | 1.179 | 15.7% |
| 4,096 → 512 × 4 | 16 | 0.814 | 0.778 | 0.766 | 0.762 | 0.756 | 5.9% |

All batch output hashes matched. A [separate probe](../validation/gguf/shared_projection_probe.cpp) verified both outputs individually on nine cases. It checked fallback on independent inputs, odd output widths, three-token inputs and a missing second packed weight. It also rejected mutable buffers, insufficient space and duplicate preparation. The batch timing excludes preparation and traces only the first warmup. Individual synchronizations showed much higher variability.

## Which weights are worth preparing?

Preparing weights in model tensor order filled almost the entire budget before the worker knew which pairs it would use. A second implementation, `active-q8`, waits until a pair passes the fusion check. Under a lock shared by all mapped shards it checks both entries, reserves enough room for missing data and copies only the required immutable weights. This path requires shared, non-owned Metal buffers. It releases copies with their source buffer. Other formats and unmatched pairs keep their ordinary path.

| Model | Paired calls with original weights | At load | On demand | On-demand payload | Load-time preparation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | 2,150 | 774 | 2,150 | 106.25 MiB | 17.88 ms |
| Qwen3.5 0.8B | 330 | 110 | 242 | 125.38 MiB | 12.10 ms |
| SmolLM2 360M | 832 | 325 | 663 | 127.62 MiB | 11.71 ms |
| Qwen2.5 1.5B | 0 | 0 | 0 | 0 | <0.01 ms |

Counts are two-row dispatches across three fresh Qwen4 requests and two per smaller model, all with 32 outputs. The smaller requests used repeated sequences of token IDs for reproducible lookup proposals. Qwen2.5 Q5_K_M exercised fallback. On-demand packing moves the copy cost into the request. Filling more of the available pairs does not guarantee lower latency.

### Complete Qwen4 requests

The following runs also used the planner and retained the first draft input. Each used the same two fixtures as above. The two-row and load-time builds ran in a later pass with reversed order for 32K. The on-demand build ran last. The load-time path uses a dedicated worker linked to a b13044 weight enumeration function. Its preparation happens outside timed requests. All other builds use the same worker executable. The paired shader applies only to short verification graphs. Prompt-rate differences are incidental to that change.

| Request | Two-row weights | Prompt tokens/s | Generated tokens/s | Target verification | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| 16K orders | Original | 865.5 | 57.21 | 15.33 s | 36.82 s |
| 16K orders | At load | 839.1 | 54.41 | 16.14 s | 38.34 s |
| 16K orders | On demand | 860.5 | 57.35 | 15.27 s | 36.88 s |
| 32K code | Original | 819.3 | 46.16 | 19.07 s | 62.17 s |
| 32K code | At load | 808.4 | 46.90 | 18.75 s | 62.36 s |
| 32K code | On demand | 794.9 | 46.16 | 19.00 s | 63.39 s |

Across all 12 long requests, the generated IDs, text, full retained FP32 score digests, batch boundaries, proposal counts, acceptance counts, rejection counts and verification widths matched their references. None used a prefix cache. This checks greedy execution on the fixtures. It does not establish equivalence for other architectures or sampling policies.

**Why the isolated gain barely moves Qwen4.** The 2,048 → 512 batch saved about 0.108 ms over 32 pairs. The short Qwen4 trace saw 50 pairs per four-token graph. Even if that batch saving transferred exactly to all 304 four-token graphs in the 16K run, it would save about 51 ms in a 36.48-second request. This is an estimate of scale. It excludes differences in scheduling and memory traffic. The much larger [2,048 → 12,288 Q5_K projection](COMPONENT_PROFILE.md) has different dimensions and a different encoding. It cannot use this Q8_0 pair. Long prompt matrix multiplication also stays on the existing path.

## Does the speedup transfer?

The on-demand build also ran structured data conversion, multilingual and code tasks on Qwen3.5, Qwen2.5 and SmolLM2. Each matched the stock tokens and text. Direct mode, lookup verification and fallback from the incompatible plugin agreed on retained FP32 scores. These checks include ordinary execution when the pair is unavailable.

For timing, the graph planner and the two-row version using the original weights ran five alternating pairs per task with both models resident, lookup enabled, no prefix reuse and up to 64 output tokens. An untimed direct score audit and both verification audits preceded each comparison. Each timed request checked generated tokens, text, input, proposal work and batch boundaries. Positive numbers indicate lower request latency. The timing gate requires median savings of at least 3%, greater than twice the median absolute deviation, with a majority of pairs faster.

| Model | Task | Plan median | Shared median | Median paired saving | Paired MAD | Clears gate |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Qwen2.5 1.5B | Copy | 656.3 ms | 655.8 ms | +0.09% | 0.05% | No |
| Qwen2.5 1.5B | Code | 905.8 ms | 901.3 ms | +0.14% | 0.37% | No |
| Qwen3.5 0.8B | Copy | 453.3 ms | 453.7 ms | -0.10% | 0.38% | No |
| Qwen3.5 0.8B | Code | 608.9 ms | 608.8 ms | -1.37% | 1.66% | No |
| SmolLM2 360M | Copy | 156.3 ms | 155.2 ms | +0.78% | 0.53% | No |
| SmolLM2 360M | Code | 181.7 ms | 180.8 ms | +0.46% | 1.70% | No |

None of the six task comparisons cleared the gate. Medians of per-pair ratios can differ from ratios of the two medians. No speedup is expected from the paired shader on this Qwen2.5 file. Its small differences illustrate the timing variability even on fallback.

**Decision.** Leave all four experiments off by default. The two-row shader has the clearest isolated benefit and requires no extra persistent memory. Broader coverage would need to address the mixed-format projections sharing the same activation, including large Q5_K matrices, while preserving each product's reduction order. A new prompt strategy must also reduce the large matrix multiplication cost. The verification-only dispatch cannot achieve the 1,600 prompt tokens/s target.

## Reproduce

Use the pinned b13044 source, release and [control fixtures](NATIVE_ENGINE.md). Set `src`, `release`, `work`, `model`, `orders`, `code` and `small_model` to local paths. Use fresh output paths and a separate build directory. The MTP plugin applies to Qwen4 only. All commands run from the repository root.

```sh
python -m validation.gguf.build_shared_projection \
  --source "$src" --release "$release" --out "$work/pairs"
for suite in shared8 shared8-batch
do
  python -m validation.gguf.screen_schedules "$suite" "$work/pairs" "$work/$suite.json" --rounds 4
done

for mode in q6-q8 graph-plan survey shared-q8 planes-q8 active-q8
do
  python -m validation.gguf.build_engine --source "$src" --release "$release" \
    --plugin qwen4-mtp --verification "$mode" --out "$work/$mode"
done
python -m validation.gguf.audit_shared --model "$model" --fixture "$orders" \
  --root "$work/graph-plan" --root "$work/shared-q8" --root "$work/planes-q8" \
  --root "$work/active-q8" --output "$work/coverage.json"
python -m validation.gguf.audit_shared --model "$model" --fixture "$orders" \
  --root "$work/q6-q8" --root "$work/graph-plan" --count 128 --retain-first \
  --output "$work/retention.json"

python -m validation.gguf.engine_fixture --model "$model" --folder "$orders" \
  --backend "$work/active-q8" --gold evidence/qwen4/verification-logits.json \
  --predictor mtp --plugin qwen4-mtp --depth 3 --draft-rows 65536 --replay \
  --retain-first --output "$work/orders-active.json"

python -m validation.gguf.audit_shared --model "$small_model" \
  --root "$work/graph-plan" --root "$work/shared-q8" --root "$work/planes-q8" \
  --root "$work/active-q8" --output "$work/small.json"
python -m validation.gguf.engine_diverse --model "$small_model" \
  --backend "$work/active-q8" --output "$work/diverse.json"
```

Repeat the long fixture with `$code` and fresh output names. Omit `--retain-first` for the original control and plain graph plan. For the graph survey, pass a survey build as the second root to `audit_shared` and inspect the `MPPLAN` and `MPSHARE` counters. To reproduce the timing pairs, use [compare_verifiers](../validation/gguf/compare_verifiers.py) with the same worker and runtime libraries for graph-plan and shared-q8. Its manifest check requires that only the Metal library differs. The load-time worker needs its own link step and cannot be substituted into that comparison.
