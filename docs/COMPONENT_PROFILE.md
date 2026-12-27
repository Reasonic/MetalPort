# Profiling dense projections, attention and experts together

[Engine setup](NATIVE_ENGINE.md) · [Weight preprocessing results](DENSE_PANELS.md) · [Previous expert schedules](JOINT_EXPERTS.md) · [Raw measurements](../evidence/engine/components.json)

**Decision** — Keep the default unchanged. The verification kernel reduced isolated projection time, but the full requests did not show a consistent gain. Both implementations are available as experimental builds.

## Which part takes the most time?

Dense projections were the largest category on this 10-core M5 with 32 GB. The largest individual dense operation was a Q5_K matrix with 2,048 inputs and 12,288 outputs. It took 261.61 ms in a sampled prompt block and 10.33 ms in a four-token check. The same shape appeared in both phases, making it a useful place to test a redesign.

| Mean sampled GPU time | 2,048 prompt tokens | Four verification tokens | One draft step |
| --- | ---: | ---: | ---: |
| Dense projections including adjacent work | 721.02 ms | 29.76 ms | 1.37 ms |
| Routed expert projections | 482.20 ms | 12.92 ms | 0.19 ms |
| Flash attention | 447.24 ms | 2.27 ms | 0.11 ms |
| Recurrent operations | 173.43 ms | 1.58 ms | 0 ms |
| Sparse index and mask | 47.55 ms | 0.49 ms | 0.04 ms |
| All sampled work including other operations | 2,307.83 ms | 53.32 ms | 1.87 ms |

The [diagnostic build](../validation/gguf/build_component_trace.py) splits GPU command buffers at potential fusion boundaries. It samples the second, fourth, sixth and eighth graph of each eligible phase. The [report](../validation/gguf/profile_components.py) checks for missing, overlapping or duplicate intervals and inconsistent query counts. The control trace covered four graphs of each kind shown. It did not capture a separate draft prefill phase.

Each interval belongs to the first encoded operation. Some dense intervals also contain a stream operation. Counting standalone dense intervals alone gives **626.12 ms for prompt processing and 25.54 ms for verification**, still the largest category in each. Flash attention excludes projections, recurrent operations and sparse index selection. Expert projection intervals include fused SwiGLU, with separate routing and weighted reduction operations counted elsewhere. Splitting command buffers changes scheduling and adds overhead. The percentages describe sampled GPU intervals and should not be used to predict end-to-end throughput directly.

A second trace sampled the same four graphs per phase with both new layouts. The 2,048 → 12,288 projection fell from **10.325 to 9.907 ms** in verification, a 4.0% reduction. All dense intervals together fell from 29.76 to 29.45 ms. The complete block was essentially unchanged at 53.32 versus 53.40 ms. In prompt processing the projection was flat at 261.61 versus 261.37 ms, all dense intervals increased from 721.02 to 736.62 ms and the full block rose from 2,307.83 to 2,428.90 ms.

## What changed

**Short verification.** The [lane layout](../validation/gguf/build_q5_lanes.py) reads adjacent segments of a compressed 256-weight block in neighboring SIMD lanes. A shuffle restores the original order before the FP32 reduction. Each lane reuses its weights for two token columns, with four output rows per SIMD group. The ordinary path handles other layouts, small matrices, incomplete output groups and graphs without four or eight matching target outputs.

**Prompt processing.** The [tile layout](../validation/gguf/build_q5_tiles.py) expands a 64-wide slice of 128 Q5_K rows into padded shared memory. Eight SIMD groups multiply it by up to 128 token rows. The kernel clamps unused weight loads and restricts the output store to valid rows and tokens. Padding is eight half values per row. The total scratch requirement is 18 KiB. Host checks include the tensor path, precision, available memory and threadgroup size.

The experimental combined build uses the wide prompt tile only for at least 8,388,608 output elements and at least half-full edge tiles. This is a provisional size rule based on the small-grid slowdown. Both schedules dispatch on tensor properties. They keep the quantized model file, FP32 accumulations, full target vocabulary and acceptance policy unchanged. The Qwen4 proposal head stays in its optional plugin.

## Isolated tests

The first verification screen alternated two rounds with eight warmups and 41 timed iterations per shape, synchronizing once per batch of independent projections. The control is `q6-q8`. Earlier pairs are `q5-q6-q8`. Each value is a median of round medians.

| Projection batch | Control | Earlier pairs | New lanes |
| --- | ---: | ---: | ---: |
| 8 × (2,048 → 12,288), four tokens | 2.912 ms | 2.732 ms | 2.709 ms |
| 6 × (4,096 → 8,192), four tokens | 2.870 ms | 2.705 ms | 2.676 ms |
| 16 × (1,024 → 4,096), four tokens | 1.288 ms | 1.076 ms | 1.082 ms |
| 8 × (2,048 → 4,096), eight tokens | 2.220 ms | 1.863 ms | 1.848 ms |

Most of the isolated gain came from pairing columns. The new layout provided a smaller additional improvement and lost slightly on the shallow projection. Increasing reuse to four columns at once raised the large case to 15.89–18.08 ms. Those variants remain test cases only.

The prompt screen used two warmups and 11 timed iterations, with dispatch diagnostics active on both builds. Padding improved the 2,048-token large case from 8.162 to 8.097 ms and the 2,044-token case from 8.179 to 8.024 ms. The 1,024-token medium case regressed from 1.569 to 1.658 ms. A second screen tested four more strides. No single stride won on every shape.

## Fresh requests

We ran Qwen4-35B-A3B UD-IQ4_XS on llama.cpp b13044. Each request generated 1,024 greedy outputs with the Qwen4 MTP plugin, depth three, replay and 65,536 candidate draft rows. Only one model was resident at a time. These times include retained score audits and exclude model loading. Each row represents one request.

| Prompt | Build | Prompt tokens/s | Generated tokens/s | Target time | Request time |
| --- | --- | ---: | ---: | ---: | ---: |
| 16K orders | Control | 859.8 | 57.63 | 15.19 s | 36.81 s |
| 16K orders | Earlier pairs | 852.5 | 56.87 | 15.41 s | 37.21 s |
| 16K orders | New lanes | 865.6 | 57.89 | 15.10 s | 36.61 s |
| 16K orders | New lanes and tiles | 767.2 | 52.42 | 16.65 s | 40.87 s |
| 32K code | Control | 735.1 | 43.16 | 20.16 s | 68.35 s |
| 32K code | Earlier pairs | 805.3 | 42.92 | 20.28 s | 64.54 s |
| 32K code | New lanes | 695.5 | 43.45 | 20.09 s | 70.67 s |
| 32K code | New lanes and tiles | 746.1 | 43.39 | 20.21 s | 67.50 s |

Orders ran control, new lanes, earlier pairs. Code ran in reverse order. All three used the same prompt kernels, yet the 32K prompt rate ranged from 695 to 805 tokens/s. That much variation makes small timing differences inconclusive. The new lanes reduced target time by 86 ms on orders and 70 ms on code relative to the control. The full code request took 2.32 s longer.

The combined schedule ran later, first on orders and then code. It adds a shape guard to the padded prompt tile and uses the same verification kernel as the lane-only run. All workers used the same executable and dependencies except the Metal library. IDs, generated text, retained full-vocabulary FP32 score hashes, prompt boundaries, cache reuse, verification widths, draft counts, acceptance counts and rejections matched their respective references. This establishes exactness on the tested greedy requests only.

We repeated the unchanged control after the candidates, first on code and then on orders. Code reached 731.5 prompt and 41.83 generated tokens/s in 69.26 seconds. Orders reached 828.7 and 55.41 in 38.24 seconds. The changes in generation speed between control runs exceeded the apparent new-lane gains on both tasks. Both repeats and both instrumented requests passed the same output and score checks as the eight regular requests. The data do not identify the cause of the timing variation.

### Distance to the throughput targets

At 1,600 prompt tokens/s the input budgets are 10.24 seconds at 16K and 20.48 seconds at 32K. At 90 generated tokens/s the 1,023 tokens after the first have a total budget of 11.37 seconds. Target evaluation alone exceeded that budget in every run. The 2,048 → 12,288 projection accounted for roughly 11% of sampled prompt GPU time and 19% of verification GPU time. Even eliminating that projection leaves substantial work in other projections, routed experts and attention.

## Generalization

Three smaller models ran five alternating pairs per task, with two resident workers, identical libraries apart from Metal, no cache reuse, a 4,096-token context, lookup proposals and 64 outputs. Each cell shows median paired request time saved by the lane change. Negative values mean the candidate took longer. All six comparisons missed the timing gate.

| Model | Copy | Code |
| --- | ---: | ---: |
| Qwen2.5 1.5B Q5_K_M | 0.47% | 2.52% |
| Qwen3.5 0.8B | −0.01% | −0.13% |
| SmolLM2 360M | −0.19% | −0.95% |

These requests check portability and fallback. They do not prove that every model uses the new kernels or gains speed. The kernels inspect the operation, quantization, strides, shape and available Metal resources. They have no model-name or layer-number allowlist. The complete model runs were on one M5. Other Apple GPU generations still need independent measurements.

We also compared the lane and combined builds with reference outputs on structured, code and multilingual inputs for all three models. The input, output and retained score hashes matched in all 18 comparisons.

### Independent projection shapes

All ten Q5_K cases matched the control bit for bit over four alternating rounds. For the four large prompt cases that exercised the wider tile, median time fell by 1.4% to 4.3%.

| Inputs → outputs | Tokens | Control | New lanes and tiles |
| --- | ---: | ---: | ---: |
| 1,536 → 11,008 | 1,024 | 2.992 ms | 2.895 ms |
| 1,280 → 5,632 | 2,048 | 2.719 ms | 2.610 ms |
| 1,024 → 8,256 | 1,088 | 1.752 ms | 1.728 ms |
| 2,048 → 1,536 | 6,144 | 3.424 ms | 3.278 ms |

A single four-token projection took 7.4% less time. A single eight-token 1,280 → 5,632 projection took 19.1% more time (1.450 to 1.727 ms). The four control medians ranged from 0.862 to 2.143 ms. To reduce synchronization overhead, we then timed batches of independent matrices with one synchronization per graph. All four batches matched exactly.

| Inputs → outputs | Tokens | Matrices | Control per batch | New lanes per batch |
| --- | ---: | ---: | ---: | ---: |
| 1,536 → 11,008 | 4 | 8 | 2.634 ms | 2.402 ms |
| 1,280 → 5,632 | 8 | 16 | 5.630 ms | 4.603 ms |
| 2,048 → 5,632 | 8 | 12 | 4.420 ms | 3.602 ms |
| 1,280 → 5,632 | 4 | 16 | 2.904 ms | 2.428 ms |

Batching changes how much independent work the GPU can overlap. These results leave the single-projection slowdown unresolved. The end-to-end tests remain the criterion for changing the default.

## Reproduce

Use the [pinned build prerequisites](VERIFICATION_SCHEDULES.md#build-and-reproduce) and prepare [fresh direct fixtures](../validation/gguf/README.md#target-only-verification-and-short-projections) with 1,024 generated IDs. The example assumes the matching Qwen4 weights. For another architecture, use its own reference scores and fixtures and omit the Qwen4 plugin options.

```sh
for mode in q6-q8 q5-q6-q8 q5-lanes q5-tiles trace-components trace-q5-tiles; do
  python -m validation.gguf.build_engine --source "$src" --release "$release" \
    --verification "$mode" --out "$work/$mode" --plugin qwen4-mtp
done

for mode in trace-components trace-q5-tiles; do
  python -m validation.gguf.profile_components --root "$work/$mode" \
    --model "$model" --gold evidence/qwen4/verification-logits.json \
    --folder "$orders_control" --output "$work/$mode.json" \
    --predictor mtp --plugin qwen4-mtp --depth 3 --draft-rows 65536 --replay
done

for mode in q5-q6-q8 q5-lanes q5-tiles; do
  python -m validation.gguf.compare_joint --model "$model" \
    --control "$work/q6-q8" --candidate "$work/$mode" \
    --fixture "$orders_control" --fixture "$code_control" \
    --gold evidence/qwen4/verification-logits.json --repeats 2 \
    --predictor mtp --plugin qwen4-mtp --depth 3 --draft-rows 65536 --replay \
    --output "$work/$mode.json"
done
```

The profile command requires a trace build and enough calls to sample a phase. The current phase detection uses flash attention query counts, graph output metadata and draft head markers. It skips phases it cannot identify. Use regular builds for speed comparisons. The paired command stages each candidate Metal library with the control worker and dependencies. It rejects unequal prompt boundaries, state reuse, score hashes, text, token IDs or proposal work.

To run the kernel screens independently, use new directories. Each builder checks the pinned source files before generating a separate build.

```sh
for part in lanes tiles transfer; do
  python -m "validation.gguf.build_q5_$part" --source "$src" --release "$release" \
    --out "$work/screen-$part"
done
for part in lanes widths; do
  python -m validation.gguf.screen_schedules "q5-$part" "$work/screen-lanes" \
    "$work/screen-$part.json" --rounds 2
done
for part in edges pitches; do
  python -m validation.gguf.screen_schedules "q5-$part" "$work/screen-tiles" \
    "$work/screen-$part.json" --rounds 2
done
python -m validation.gguf.screen_schedules q5-transfer "$work/screen-transfer" \
  "$work/screen-transfer.json" --rounds 4
python -m validation.gguf.screen_schedules q5-repeat "$work/screen-transfer" \
  "$work/screen-repeat.json" --rounds 4
```
