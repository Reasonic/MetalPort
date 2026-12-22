# Faster verification on Apple silicon

These experiments change how Metal reads quantized weights when verifying several proposed tokens. They keep greedy acceptance, vocabulary size, stored weights, quantization, model state and FP32 reduction order fixed. The regular engine still uses the original schedule. The tests below ran on a 10-core Apple M5 with 32 GB, using llama.cpp b13044.

[Engine setup](NATIVE_ENGINE.md) · [Measurements](../evidence/engine/short-verification.json) · [Published control](../evidence/engine/m5.json)

## What changed

- **Q6_K** shares the same weight block across four token columns. Previously only large output layers qualified. Internal projections are eligible when four or eight target rows are scored, the inner dimension is a multiple of 256, there are at least 256 output rows and the buffer strides and row grouping are supported. The selector reads the actual number of target outputs from the graph. A four-token prefill tail with one output stays on the normal path.
- **Q8_0** computes two output rows across four token columns. Each SIMD group writes one subtotal per output and column. One threadgroup barrier makes these visible before the final sum. Extra lanes supply zero in registers. This removes the per-column shared-memory clear and repeated barriers. The new schedule needs four SIMD groups, paired rows and four or eight verified tokens.
- **Q5_K** stays on the existing four-row path. Moving the four token columns next to one another saved about 1% on the tested graph. Reducing the row count to force sharing hurt some shapes.

The selectors use tensor and graph properties. They do not inspect a model name, prompt, expected continuation or layer number. The Qwen4 head remains a separate, explicitly selected plugin.

See [weight reuse during verification](WEIGHT_REUSE.md) for the optional Q5_K pair build and the routed expert experiments.

## Build and reproduce

Use the [pinned source and binaries](QWEN4_METALPORT.md#build-once). Choose a new directory for each build. Omit the plugin on ordinary models. For the optional Qwen4 tests, add `--plugin qwen4-mtp` to each build and use the [long fixture check](NATIVE_ENGINE.md#optional-qwen4-plugin).

```sh
for mode in standard q6 q6-q8; do
  python -m validation.gguf.build_engine --source "$src" --release "$release" \
    --out "$work/$mode" --verification "$mode"
done
python -m validation.gguf.compare_verifiers --control "$work/standard" \
  --candidate "$work/q6-q8" --model "$model" --output "$work/comparison.json"
```

The smaller-model comparison keeps two workers resident. Use it only if both fit comfortably. It verifies that only the Metal library differs, obtains stock answers separately, checks the retained score digest against native direct generation and alternates five timed pairs per prompt. Each side runs the same lookup predictor, with a fresh context for each request. The 64-token copy and Python refactoring prompts exercise different levels of reuse. Reports reject changes to input, output, text, prompt boundaries, verification widths, draft counts, accepted counts or rollback counts. The build and calibration costs are outside timing.

### Kernel screens

Each screen uses four rounds, reversing order every round. Tensor hashes cover every FP32 output. The first screen includes launch and synchronization time per projection. The grouped probes synchronize once per graph of independent projections, recording 41 samples after eight warmups. Quantized fixture rows repeat to bound setup time. They measure GPU work under a synthetic load.

```sh
for suite in locality depths q8; do
  python -m "validation.gguf.build_verify_$suite" --source "$src" --release "$release" \
    --out "$work/probe-$suite"
  python -m validation.gguf.screen_schedules "verify-$suite" \
    "$work/probe-$suite" "$work/$suite.json" --rounds 4
done
python -m validation.gguf.screen_schedules verify-batch \
  "$work/probe-locality" "$work/batch.json" --rounds 4
```

| Grouped projection | Control | Candidate | Time saved |
| --- | ---: | ---: | ---: |
| Q6_K 256 × 4,096, 4 tokens | 2.52 ms | 1.49 ms | 40.8% |
| Q6_K 8,960 × 1,536, 4 tokens | 1.67 ms | 1.20 ms | 28.3% |
| Q6_K 1,536 × 256, 4 tokens | 0.36 ms | 0.30 ms | 17.2% |
| Q8_0 960 × 960, 4 tokens | 0.92 ms | 0.63 ms | 31.1% |
| Q8_0 2,048 × 8,192, 4 tokens | 1.52 ms | 1.27 ms | 16.2% |

The Q6 sweep covered eight input widths at 4,096 output rows plus two shapes from Qwen2.5. A separate trace confirmed 238 new dispatches at each of those two shapes in the real copying request. SmolLM2 and Qwen3.5 in this test use no Q6 weights. They provide fallback controls for Q6 alone and exercise Q8 in the combined build.

## Whole requests

The 35B model runs one worker at a time. The two long inputs use a 65,536-row draft shortlist, full target vocabulary, depth three, replay and 1,024 output tokens. Timing includes score hashing on both sides. `target_ms` covers only verification during generation. Worker wall time includes prompt processing, proposals, selection and state updates. It excludes loading. The first screen limited Q6 sharing to one K block. The broader build ran before its matched control to check the opposite order. These are separate experiments, each with one observation per configuration and prompt.

| Request | Schedule | Prompt tokens/s | Generated tokens/s | Verification | Worker total |
| --- | --- | ---: | ---: | ---: | ---: |
| 16K orders | Standard | 857.5 | 54.5 | 16.22 s | 37.89 s |
| 16K orders | Q6 | 865.1 | 56.7 | 15.44 s | 36.99 s |
| 16K orders | Q6 + Q8 | 856.0 | 56.2 | 15.53 s | 37.35 s |
| 32K code | Standard | 824.3 | 44.9 | 19.65 s | 62.53 s |
| 32K code | Q6 | 812.4 | 45.8 | 19.11 s | 62.67 s |
| 32K code | Q6 + Q8 | 805.5 | 46.5 | 18.88 s | 62.70 s |

All six runs matched the direct token IDs, text, batch boundaries and complete FP32 score digests. Each build accepted 717 of 914 draft tokens on orders and 650 of 1,116 on code. The combined run came after the Q6 comparison. It has no separate adjacent control, so small differences between the two candidates remain uncertain.

Q6 verification was faster on both prompts, while total time on 32K code increased by 0.13 s. Prompt processing still accounts for most of that request. These schedules affect verification only. Variation in prompt throughput is not evidence of a prefill speedup.

**Separate GPU selection check.** With score hashing disabled and GPU greedy selection requested, the published build reached 852.8 prompt and 55.6 generated tokens/s on 16K orders. Q6 reached 853.5 and 56.6 respectively. Worker time fell from 37.61 to 37.27 seconds. Both runs matched every generated ID and the text. These two observations do not establish a default speedup or compare GPU score vectors. In the Q6 run, verification alone took 15.87 seconds. Generating 1,023 tokens after the first at 90 tokens/s allows 11.37 seconds for the entire decode, including proposals and replay.

### Transfer to smaller models

Every candidate was compared to the published verifier with lookup enabled on both sides. This measures the additional benefit of the kernel changes. The [earlier engine comparison](NATIVE_ENGINE.md#m5-results) measured lookup versus direct generation, so the percentages have different baselines.

| Model | Request | Q6 only, paired savings | Standard median | Q6 + Q8 median | Q6 + Q8 paired savings |
| --- | --- | ---: | ---: | ---: | ---: |
| SmolLM2 360M | Copy | 0.1% | 184 ms | 157 ms | **14.6%** |
| SmolLM2 360M | Code | 0.1% | 213 ms | 186 ms | **13.8%** |
| Qwen2.5 1.5B | Copy | 1.3% | 682 ms | 670 ms | 1.4% |
| Qwen2.5 1.5B | Code | 0.2% | 937 ms | 929 ms | 0.9% |
| Qwen3.5 0.8B | Copy | 0.7% | 493 ms | 454 ms | **7.9%** |
| Qwen3.5 0.8B | Code | 0.0% | 612 ms | 613 ms | 1.5% |

The time columns show the medians for the Q6 + Q8 experiment. Paired savings use the median of each pair's percentage change. The two medians can disagree, as in Qwen3.5 code. Only the bold entries cleared the 3% timing threshold and noise checks. On SmolLM2 and Qwen3.5 the Q6-only difference measures run variation because the tested weights have no Q6 tensors.

Each smaller model also ran a structured conversion, a multilingual question and code refactoring with the Qwen4 plugin deliberately requested. It stayed inactive. All nine inputs matched the stock text and IDs and the direct FP32 digest with both candidate builds. The combined build also passed 21 forced rejections across the three models, with every retained score digest matching the original direct control. These are greedy, single-sequence tests on specific weights.

### Choosing a build

Start with the standard verifier. The combined build is worth measuring on Q8-heavy workloads. Choose a short verification mode only after running the comparison on the actual hardware, weights and prompt distribution. Keep direct generation for unqualified workloads. No new model head, external service or training data is needed for either projection change.
