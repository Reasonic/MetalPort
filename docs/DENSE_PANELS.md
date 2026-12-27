# Does preprocessing make dense projections faster?

[Shared projections](SHARED_PROJECTIONS.md) · [Component profile](COMPONENT_PROFILE.md) · [Raw measurements](../evidence/engine/dense-panels.json) · [Reproduction](#reproduce)

**Keep the current defaults.** On this 10-core M5 with 32 GB, unpacking Q5_K weights ahead of time increased latency even when eight multiplies shared the result. The most promising Q8_0 experiment kept weights compressed until each GPU threadgroup needed them. Its benefit depended on the projection shape.

## The cost of preparing weights

The hottest Q5_K product in the [joint profile](COMPONENT_PROFILE.md) has 2,048 inputs, 12,288 outputs and 2,048 prompt tokens. The existing kernel shares each unpacked tile across 128 tokens. That leaves 16 groups unpacking the same weights. Our first question was how much time we could save by doing that conversion once.

The [staging experiments](../validation/gguf/build_projection_stage.py) give the graph allocator a temporary area after the output tensor. A Metal kernel prepares the weights, then a barrier makes the results visible to all token groups. The ordinary model file and input precision stay unchanged. There is no persistent cache or lifetime assumption about mapped weights.

| Best time in each family | Control | Candidate | Extra device buffer per product |
| --- | ---: | ---: | ---: |
| FP16 rows | 8.146 ms | 21.829 ms | 48 MiB |
| FP16 grouped in 64-feature panels | 8.138 ms | 13.746 ms | 48 MiB |
| FP16 panels copied into threadgroup memory | 8.134 ms | 9.485 ms | 48 MiB |
| Integer codes with separate FP32 scales and offsets | 8.132 ms | 8.955 ms | 30 MiB |
| Four readers per row, up to 256 tokens per tile | 8.139 ms | 9.051 ms | None |

Each row reports the lowest median among the tested variants in that family, measured over two alternating rounds. The [four-reader design](../validation/gguf/build_projection_fan.py) keeps the original compressed format. Each lane reconstructs eight values from each of two adjacent groups. The [compact design](../validation/gguf/projection_codes.metal) stores one byte per integer code and eight coefficient bytes per 32 codes. It reconstructs the same half values on chip. The space figures are additional scratch for this matrix, independent of the input, output and original weights.

### Would a persistent cache pay off?

The [reuse probe](../validation/gguf/build_projection_reuse.py) prepares the panel once and issues eight serialized products on the same inputs and output, with a barrier between writes. The control executes the same eight products using the existing fused unpacker. Each timing below is the median total divided by eight. The probe checks the final FP32 output. It is an optimistic reuse test, with no intervening layers or model-load cost. A production cache would also need eviction and invalidation.

| Layout | Time per multiply |
| --- | ---: |
| Existing compressed weights | 7.961 ms |
| Precomputed integer codes and coefficients | 8.739 ms |
| Precomputed FP16 panels with on-chip copying | 9.504 ms |

Even with reuse, the compact representation took 9.8% longer. The results are consistent with the extra cost of moving larger weight representations. We did not measure memory traffic directly. The original Q5_K block uses 176 bytes per 256 weights. This matrix occupies 16.5 MiB compressed, compared with 30 or 48 MiB prepared. Only the current tile needs to be expanded on the original path.

## Streaming narrow Q8_0 projections

The [streaming kernel](../validation/gguf/projection_stream.metal) reads Q8_0 blocks directly. Two 8 KiB on-chip buffers alternate. Each threadgroup prepares a 64-feature slice while retaining the previous slice until all readers are finished. The next synchronization publishes the new data and protects the old bank before its next use. This avoids allocating a converted matrix. Conversion to half and accumulation into FP32 follow the reference path.

The [experimental selector](../validation/gguf/build_projection_stream.py) uses dimensions and resource limits. It requires a Metal tensor path, contiguous two-dimensional tensors, default precision, FP32 activations and outputs, at least 16 KiB of threadgroup memory and 128 threads per group. Eligible products have at least 3,072 input features, 128–508 output features in multiples of four, and at least 2,048 tokens. The input width and token count must be multiples of 128. Shapes outside those limits use the existing kernels. No model or layer name participates in selection.

The initial screen of eleven shapes suggested smaller output widths might benefit. The single-dispatch timings varied considerably, especially on short operations. We froze the rule before testing six new shapes, two earlier shapes and three fallback cases. Each sustained round uses 16 warmups and 65 timed iterations per product. The screen checks all 81 dispatches per selected shape and rejects any unexpected dispatch on a fallback.

| Inputs → outputs | Tokens | Control | On-chip panels | Time saved |
| --- | ---: | ---: | ---: | ---: |
| 3,584 → 256 | 3,072 | 0.998 ms | 0.809 ms | 18.9% |
| 7,168 → 448 | 2,048 | 1.640 ms | 1.422 ms | 13.3% |
| 5,120 → 324 | 4,096 | 1.991 ms | 1.562 ms | 21.6% |
| 4,096 → 192 | 8,192 | 2.143 ms | 1.526 ms | 28.8% |
| 6,144 → 256 | 2,560 | 1.065 ms | 0.916 ms | 14.0% |
| 10,240 → 384 | 2,048 | 2.068 ms | 1.693 ms | 18.1% |
| 8,192 → 260 (Qwen4 shape) | 2,048 | 1.081 ms | 1.072 ms | 0.8% |
| 6,144 → 384 (earlier screen) | 4,096 | 2.299 ms | 1.864 ms | 18.9% |

Each figure is the median of four alternating round medians. The candidate won 23 of 24 comparisons across the six new synthetic cases. All eight selected products and three fallback cases returned identical FP32 hashes. The holdout results demonstrate coverage of other matrix dimensions. They do not establish a whole-model speedup. For the Qwen4 shape, saving roughly 0.009 ms per product across 80 calls would save about 0.7 ms per 2,048-token block if the measurements transferred directly.

## Fresh end-to-end requests

On Qwen4-35B-A3B UD-IQ4_XS, the selected path ran 80 times on the 8,192 → 260 projection during a separate 4,096-token trace. That trace matched 32 output token IDs and retained FP32 scores. Only the eligible 2,048-token block selected the new kernel. A 2,044-token tail kept the reference path.

For throughput we used one fresh worker at a time, the same llama.cpp b13044 engine executable, libraries apart from Metal, weights, prompts, MTP plugin, depth three, replay and 65,536 draft rows. Each request generated 1,024 greedy tokens with retained full-vocabulary score checks. Model loading is excluded. Orders ran control first and code ran candidate first. The candidate is the `q8-narrow` experimental build. Both builds used the same verification kernels.

| Prompt | Build | Prompt tokens/s | Generated tokens/s | Prompt time | Full request |
| --- | --- | ---: | ---: | ---: | ---: |
| 16K orders | Control | 864.0 | 57.68 | 18.96 s | 36.71 s |
| 16K orders | Candidate | 854.0 | 57.64 | 19.19 s | 36.94 s |
| 32K code | Control | 824.5 | 46.80 | 39.74 s | 61.61 s |
| 32K code | Candidate | 813.5 | 46.45 | 40.28 s | 62.31 s |

Prompt throughput fell by 1.2% and 1.3%. The candidate took 0.23 and 0.70 seconds longer overall. One pair per workload gives limited precision, especially given the [previous control variation](COMPONENT_PROFILE.md#fresh-requests). The measured differences do not justify changing the default. Greedy token IDs, text, retained FP32 score hashes, verification widths and proposal counts matched in both pairs. The tests did not measure sampling quality or other GPU generations.

The same candidate build ran Qwen2.5 1.5B, Qwen3.5 0.8B and SmolLM2 360M on code, structured conversion and multilingual prompts. Direct decoding, lookup proposals and the incompatible MTP plugin's fallback matched stock tokens and text. Retained score hashes matched the earlier audited runs on all nine prompts. These shorter requests test portability and fallback behavior. They do not establish acceleration on those models.

## Reproduce

Use the [pinned prerequisites](VERIFICATION_SCHEDULES.md#build-and-reproduce). Set `src` and `release` to the b13044 source and stock binary directory. Use a new `work` directory. The screen builders are validation tools. The eight-product library deliberately repeats work and is excluded from the engine builder.

```sh
for family in stage reuse stream fan; do
  python -m "validation.gguf.build_projection_$family" --source "$src" \
    --release "$release" --out "$work/$family"
done
for suite in stage stage-slab stage-local stage-codes; do
  python -m validation.gguf.screen_schedules "$suite" "$work/stage" "$work/$suite.json" --rounds 2
done
for suite in stream8 stream-depth; do
  python -m validation.gguf.screen_schedules "$suite" "$work/stream" "$work/$suite.json" --rounds 2
done
for suite in slender panels; do
  python -m validation.gguf.screen_schedules "$suite" "$work/stream" "$work/$suite.json" --rounds 4
done
python -m validation.gguf.screen_schedules reuse8 "$work/reuse" "$work/reuse8.json" --rounds 2
python -m validation.gguf.screen_schedules q5-fan "$work/fan" "$work/q5-fan.json" --rounds 2
```

For the real requests, prepare the [direct fixtures](../validation/gguf/README.md#target-only-verification-and-short-projections) and use the matching weights and reference hashes. Only the Qwen4 proposal head requires the plugin. The projection code is independent of it.

```sh
for mode in q6-q8 q8-narrow; do
  python -m validation.gguf.build_engine --source "$src" --release "$release" \
    --verification "$mode" --out "$work/$mode" --plugin qwen4-mtp
done
python -m validation.gguf.compare_joint --model "$model" \
  --control "$work/q6-q8" --candidate "$work/q8-narrow" \
  --fixture "$orders_control" --fixture "$code_control" --repeats 1 \
  --gold evidence/qwen4/verification-logits.json --predictor mtp \
  --plugin qwen4-mtp --depth 3 --draft-rows 65536 --replay \
  --output "$work/long.json"
python -m validation.gguf.engine_diverse --model "$small_model" \
  --backend "$work/q8-narrow" --output "$work/small.json"
```

Use a fresh output path for each additional model. Run `python -m pytest -q tests/test_gguf_dense_panels.py` to check the recorded measurements and layout invariants.
