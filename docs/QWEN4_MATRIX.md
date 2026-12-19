# Qwen4 dense and expert matrix multiplication on M5

On a 10-core M5 MacBook Pro with 32 GB of unified memory, Qwen4-35B-A3B UD-IQ4_XS processed **853 tokens/s at 16K** and **826 tokens/s at 32K**. The median gains were small and individual runs overlapped. This is an opt-in experiment. The 1,000 tokens/s goal remains open.

## Fresh prompts

| Prompt | Fused control | Matrix build | Median gain | Time to first token | Generation |
|---|---:|---:|---:|---:|---:|
| [16,384 order-analysis tokens](../evidence/qwen4/iq4-matrix-16k.json) | 845.9 tokens/s | 852.5 tokens/s | 0.8% | 19.37 → 19.22 s | 36.23 → 35.80 tokens/s |
| [32,768 code tokens](../evidence/qwen4/iq4-matrix-32k.json) | 814.2 tokens/s | 825.6 tokens/s | 1.4% | 40.26 → 39.69 s | 34.43 → 34.98 tokens/s |

Both builds used the same b13044 server, verified GGUF shards, CPU-mapped per-layer embeddings, Flash Attention, 4,096-token batches and 2,048-token microbatches. The code prompt came from b13044’s `ggml/src/ggml.c`. Startup and tokenization are excluded. Each build processed the whole input once for warmup and three times for measurement. Each request used zero cached tokens and no speculative decoding. All 16 requests, including warmups, matched the archived input, generated token IDs and output text hashes for the corresponding prompt. Each response contained 192 greedy tokens.

- At 16K the control ran first at 851.4, 845.9 and 837.1 tokens/s. The new build measured 845.3, 852.9 and 852.5. Median time including generation fell from 24.69 to 24.55 seconds.
- At 32K the new build ran first at 805.7, 827.9 and 825.6 tokens/s. The control measured 812.4, 814.2 and 816.7. Median time including generation fell from 45.81 to 45.15 seconds.

Three measured runs per build are insufficient to establish a consistent end-to-end gain of this size. The generation rate moved in opposite directions at the two lengths. Exact results on these prompts do not guarantee identical behavior on other devices or inputs.

## Kernel changes

The [opt-in builder](../validation/gguf/build_matrix_v6.py) uses a clean llama.cpp b13044 tree. The control is the [fused Metal backend](QWEN4_FUSION.md). Only the matrix build changes these two paths.

- The [Q5_K dense kernel](../validation/gguf/dense_pair.metal) unpacks adjacent 32-value groups together. Both groups share packed bytes. The tensor unit receives 64 values per step, halving the number of synchronizations in the accumulation loop. Threadgroup storage for weights rises from 4 to 8 KiB. This path needs FP32 activations, at least 512 input features, 128 output features and 256 tokens in a batch. Other shapes use the previous kernel.
- The [Q4_K expert kernel](../validation/gguf/expert_q4.metal) extracts four numbers from each 32-bit load. It retains the original half-precision division for the high nibble and uses FP32 scaling before conversion to the weight tile format. Routing, active experts, output slots and accumulation order are unchanged. It inherits the [64-assignment expert path](QWEN4_MOE.md). IQ4_XS expert weights keep the previous implementation.

Neither change depends on the model name. Both require the Metal tensor API. The normal MetalPort defaults and installed server are unchanged.

## Isolated measurements

| Operation | Fused control | Matrix build | Time saved |
|---|---:|---:|---:|
| Q5_K, 2,048 tokens, 2,048 → 12,288 | 9.351 ms | 8.595 ms | 8.1% |
| Q5_K, 513 tokens, 1,536 → 769 | 0.384 ms | 0.368 ms | 4.1% |
| Q4_K experts, uniform routing | 4.096 ms | 3.973 ms | 3.0% |
| Q4_K experts, skewed routing | 4.502 ms | 4.426 ms | 1.7% |

The two expert rows use 2,048 tokens, 512 → 2,048 features and eight assignments per token across 256 experts. The [timings](../evidence/qwen4/iq4-matrix-timings.json) show four rounds in alternating build order. Each value is the median of four round medians, with 16 warmups and 65 measurements per round. Each timed operation includes submission and synchronization. The [harness](../validation/gguf/time_fusion.py) checks binary hashes and rechecks tensor hashes against both builds in each round.

The [correctness report](../evidence/qwen4/iq4-matrix-tensors.json) covers 16 attention cases and 78 other outputs. All 94 matched byte for byte. The [additional checks](../validation/gguf/prefill_probe.cpp) use distinct weight rows and include boundaries, uneven lengths, padded routing, concentrated and uniform assignments, and an unchanged IQ4_XS control. These are synthetic operator tests. The end-to-end results cover one model on one Mac.

## Experiments left out

Two alternating scratch buffers did not improve expert times. Increasing the expert reduction step from 32 to 64 made the tested cases slower despite helping the dense projection. Transposing the scheduling grid was slower, and packing routed inputs required another memory pass. A paired lookup table for IQ4_XS offered little benefit. The early Q8_0 speedup disappeared after warming the control. None of those changes are enabled.

## Gap to 1,000 tokens/s

Prompt processing needs a further 14.7% reduction in time at 16K and 17.4% at 32K. The latter means saving about 6.9 seconds. The [32K profile](../evidence/qwen4/iq4-matrix-32k.json) sampled graphs 4, 8, 12 and 16. Compared with the [archived fused profile](../evidence/qwen4/iq4-fusion-32k.json), dense work fell from 3,111 to 2,973 ms and expert work from 2,189 to 2,175 ms. The diagnostic instrumentation changes scheduling. These samples are excluded from the throughput measurements and are useful only as a guide to where time goes.

Dense and expert projections still took 51.6% of the sampled GPU time. If that share held across the request, meeting the 32K goal through matrix multiplication alone would require cutting that work by about 34%. The next useful experiment is to share the routing pass between the gate and up projections when they use identical token assignments. Their IQ4_XS weights still use the earlier kernel.

The [next experiment](QWEN4_EXPERT_PAIR.md) shares routing between the two expert projections and computes SwiGLU before writing the result.

## Reproduce

Set `source_dir` to a clean [b13044 source tree](https://github.com/ggml-org/llama.cpp/tree/b13044), `release` to the extracted macOS ARM64 release and `model` to the first [verified UD-IQ4_XS shard](QWEN4_BENCHMARK.md#running-the-4k-and-16k-test). Use Xcode with Metal support, CMake and Ninja. Start with an unused output directory from the repository root.

```sh
set -e
dir=.cache/qwen4-matrix
python3 -B -m validation.gguf.build_matrix_v6 --source "$source_dir" --release "$release" --out "$dir"
python3 -B -m validation.gguf.check_prefill --matrix "$dir" "$dir/tensors.json"
python3 -B -m validation.gguf.time_fusion --matrix "$dir" "$dir/tensors.json" "$dir/timings.json"

for mode in fusion matrix; do
  python3 -B -m validation.gguf.orders --server "$dir/$mode/llama-server" --model "$model" \
    --cpu-ple --profile b4096+ub2048 --context 18432 --lengths 16384 --tokens 192 \
    --repeats 3 --out "$dir/orders-$mode.json"
done
python3 -B -m validation.gguf.prefill_trials --fusion "$dir/orders-fusion.json" \
  --matrix "$dir/orders-matrix.json" --output "$dir/orders-report.json"

for mode in matrix fusion diagnostic; do
  runs=3
  if [ "$mode" = diagnostic ]; then runs=1; fi
  python3 -B -m validation.gguf.orders --server "$dir/$mode/llama-server" --model "$model" \
    --source-file "$source_dir/ggml/src/ggml.c" --cpu-ple --profile b4096+ub2048 \
    --context 34816 --lengths 32768 --tokens 192 --repeats "$runs" --out "$dir/code-$mode.json"
done
python3 -B -m validation.gguf.prefill_trials --fusion "$dir/code-fusion.json" \
  --matrix "$dir/code-matrix.json" --profile-log "$dir/code-diagnostic.log" \
  --output "$dir/code-report.json"
```

The diagnostic step is optional. Skip it and omit `--profile-log` when testing another architecture or prompt length.
