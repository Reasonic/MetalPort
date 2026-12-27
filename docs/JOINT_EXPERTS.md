# One routing plan for an expert block

[Engine guide](NATIVE_ENGINE.md) · [Previous weight reuse experiments](WEIGHT_REUSE.md) · [M5 measurements](../evidence/engine/joint-experts.json)

The experimental `q6-q8-joint` build schedules the gate projection, up projection, SwiGLU and down projection together. It reuses the stored quantized weights and the existing tensor allocations. Its two schedules address different costs.

* **Prompt processing** builds one list of live token slots per expert. SwiGLU writes the intermediate in that order. Down consumes contiguous rows from the same list and restores the original token and slot at the final store. A separate zero pass handles missing routes. The compact16 variant moves the existing conversion to half precision from each down tile's load to the SwiGLU store. The accumulator stays FP32. For 2,048 tokens with eight routes and 512 hidden channels this reduces the live intermediate from 32 MiB to 16 MiB. The graph still reserves the original buffer.
* **Verification** saves 32 small routing records as a side effect of the first gate tile. The down kernel reads these records instead of scanning all the expert IDs again for every output tile. This costs 512 bytes of scratch in an unused private projection. An explicit dependency separates the two dispatches. The downstream weighted sum still runs in the original slot order.

## End-to-end results

**Keep the current defaults.** Combining the two schedules improved generated tokens/s by 0.6% at 16K and 0.3% at 32K in this run. The total request took 0.32 s longer at 16K and 0.02 s longer at 32K. These small differences do not establish a speedup.

A 10-core Apple M5 with 32 GB ran Qwen4-35B-A3B UD-IQ4_XS on llama.cpp b13044. Each pair used one worker at a time, with identical binaries except the Metal library. The control was `q6-q8`. Both workers generated 1,024 tokens greedily using the optional MTP plugin, depth three, replay and a 65,536-row draft shortlist. The target evaluated the full vocabulary. Worker time includes the score audit and excludes model loading.

| Change | Prompt | Prompt tokens/s, control → test | Generated tokens/s, control → test | Worker seconds, control → test |
| --- | --- | ---: | ---: | ---: |
| Saved routes | 16K orders | 868.7 → 861.7 | 57.37 → 58.24 | 36.70 → 36.58 |
| Saved routes | 32K code | 810.8 → 802.0 | 46.49 → 46.65 | 62.43 → 62.79 |
| Compact16 | 16K orders | 862.5 → 825.8 | 57.58 → 55.92 | 36.77 → 38.14 |
| Compact16 | 32K code | 827.2 → 829.6 | 46.77 → 46.61 | 61.50 → 61.46 |
| Combined | 16K orders | 867.9 → 848.5 | 56.41 → 56.75 | 37.02 → 37.34 |
| Combined | 32K code | 812.8 → 810.9 | 46.61 → 46.77 | 62.27 → 62.29 |

These are single pairs per prompt and build. The isolated changes ran candidate first on orders and control first on code. The combined experiment reversed that order. A CPU build overlapped the first compact16 orders measurement, so that timing is confounded. The verification change only affects short batches. Prompt throughput differences in that experiment are a useful indication of run-to-run variation.

All 12 runs matched the direct controls for tokens, text, prompt boundaries and retained full-vocabulary FP32 score hashes. Matched workers also agreed on proposal counts, rejection counts and verification widths. These checks cover the measured greedy requests. They do not establish equivalence for other quantizations or sampling strategies.

### What remains for 1,600 prompt and 90 generated tokens/s

| Combined run | Prompt time | Prompt budget | Time scoring target alone | Total decode budget |
| --- | ---: | ---: | ---: | ---: |
| 16K orders | 19.31 s | 10.24 s | 15.43 s | 11.37 s |
| 32K code | 40.41 s | 20.48 s | 18.74 s | 11.37 s |

The first output is counted with the prompt, leaving 1,023 timed decode tokens. Even free drafting and rollback would leave target scoring over budget. Assuming the other decode costs stay fixed, target time would have to fall by about 43% at 16K and 56% at 32K. The most useful next test is to time dense projections, attention and expert computation together on a real verification batch. That would show how much of the target budget is available to save in each component.

The [component profile and Q5_K experiments](COMPONENT_PROFILE.md) measure which operations dominate the same verification graph.

## Performance by routing pattern

Four rounds alternated forward and reverse build order. Times are medians of per-round medians, in milliseconds. The verification graph includes the weighted sum and six independent weight banks. Each token selects eight routes. With four tokens the mixed pattern selects 21 different experts, shared selects eight and distinct selects 32.

| Verification, first screen | Mixed | Shared | Distinct |
| --- | ---: | ---: | ---: |
| Control | 1.902 | 1.698 | 2.756 |
| Save routes while computing SwiGLU | 1.887 | 1.624 | 2.761 |
| Sort routes in a separate dispatch | 1.911 | 1.614 | 2.774 |
| Sort and stripe activations by 32 channels | 1.909 | 1.618 | 2.794 |

| Verification, second screen | Mixed | Shared | Distinct |
| --- | ---: | ---: | ---: |
| Control | 1.910 | 1.695 | 2.781 |
| Save routes | 1.900 | 1.623 | 2.769 |
| Pack 32 consecutive values per down lane | 1.902 | 1.623 | 2.757 |
| Group four gate SIMD groups | 1.909 | 1.669 | 2.750 |
| Four groups with lane packing | 1.916 | 1.678 | 2.753 |

Sorting helped the fully shared case most. The simpler saved plan performed better on mixed routes in both screens. The short tests used 41 measured iterations after eight warmups per case. All six alternatives matched every FP32 output digest across 17 cases. The extra tests cover repeated experts, holes, padded IDs, other widths, distinct ID tensors, visible intermediate tensors and isolated down projections.

| Prompt graph through down | Uniform | Skewed | Single expert |
| --- | ---: | ---: | ---: |
| Control | 11.668 | 12.472 | 0.424 |
| Compact FP32 | 11.548 | 12.309 | 0.369 |
| Compact16 | 11.198 | 11.886 | 0.640 |

Uniform and skewed use 2,048 tokens, 256 experts, eight routes and 2,048 × 512 projections. The single-expert stress case uses 257 tokens, two slots and 768 × 512 projections. Compare each column vertically. Compact16 reduced the first two times by 4.0% and 4.7% but had a higher median on the small concentrated case. That case was noisy, ranging from 0.35 to 0.65 ms for control and 0.35 to 0.67 ms for compact16. Each round measured 11 iterations after two warmups. Both layouts matched all seven digests, including tile boundaries, empty routes, a visible SwiGLU result and a short batch.

## Where it applies

The [short](../validation/gguf/build_joint_experts.py) and [prompt](../validation/gguf/build_joint_prompt.py) selectors inspect graph connectivity, strides, types, dimensions, alignment, capacity and buffer overlap. They require private IQ4_XS gate and up products, SwiGLU, identical route tensors and a Q4_K down projection. A caller exposing an intermediate keeps the ordinary layout. Four-token verification requires eight slots, a 512-channel intermediate and a down output divisible by 16. The tensor prompt path requires at least 256 tokens and a hidden width of at least 512 divisible by 256. Neither path selects a model by name. Both reuse existing graph storage. Neither repacks the model file.

The short run on a 4,096-token prompt confirmed 959 joint dispatches with saved routes and with sorting. A separate compact16 trace recorded 52 prompt dispatches. The combined build ran both paths with those same dispatch counts and identical score hashes. The traces used 64 generated IDs. Timings exclude tracing. Qwen2.5 1.5B, Qwen3.5 0.8B and SmolLM2 360M exercise fallback and plugin isolation on code, multilingual and structured tasks. Only Qwen4 exercised these specific routed kernels in a full model. A second compatible MoE checkpoint and repeated gains on complete requests are still needed before wider rollout.

## Reproduce

Start with the [pinned build prerequisites](VERIFICATION_SCHEDULES.md#build-and-reproduce) and [direct fixtures](../validation/gguf/README.md#target-only-verification-and-short-projections). Use fresh output directories. The example assumes the matching Qwen4 weights and two 1,024-output fixtures.

```sh
for mode in q6-q8 q6-q8-joint; do
  python -m validation.gguf.build_engine --source "$src" --release "$release" \
    --out "$work/$mode" --verification "$mode" --plugin qwen4-mtp
done
python -m validation.gguf.compare_joint --model "$model" \
  --control "$work/q6-q8" --candidate "$work/q6-q8-joint" \
  --gold evidence/qwen4/verification-logits.json \
  --fixture "$orders_control" --fixture "$code_control" \
  --predictor mtp --plugin qwen4-mtp --depth 3 --draft-rows 65536 --replay \
  --repeats 2 --output "$work/joint.json"

for part in experts prompt; do
  python -m "validation.gguf.build_joint_$part" --source "$src" --release "$release" \
    --out "$work/$part"
  python -m validation.gguf.screen_schedules "joint-$part" "$work/$part" \
    "$work/$part.json" --rounds 4
done
```

The [comparison command](../validation/gguf/compare_joint.py) checks both manifests and stages a temporary copy of the control runtime with the candidate Metal library. It alternates run order across fixtures and repetitions. The command rejects different input IDs, output IDs, text, score hashes, prompt boundaries, cache reuse or proposal work. Run the expert screen in one pass for all variants. The recorded measurements split it into two groups with the same control and saved-route build.
