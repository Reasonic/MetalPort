# Qwen4 long prompts on M5 with fused Metal kernels

The new Metal backend processed **848 tokens/s at 16K** and **810 tokens/s at 32K** on a 10-core M5 MacBook Pro with 32 GB of unified memory. It saved 1.62 and 2.54 seconds respectively before the first token. The 1,000 tokens/s target remains open.

## Paired results

| Fresh prompt | Previous build | Fused build | Prompt speed gain | First token | Generation |
|---|---:|---:|---:|---:|---:|
| [16,384 order-analysis tokens](../evidence/qwen4/iq4-fusion-16k.json) | 782.1 tokens/s | 847.7 tokens/s | 8.4% | 20.95 → 19.33 s | 35.45 → 35.92 tokens/s |
| [32,768 code tokens](../evidence/qwen4/iq4-fusion-32k.json) | 761.8 tokens/s | 809.7 tokens/s | 6.3% | 43.02 → 40.48 s | 34.63 → 34.54 tokens/s |

Each build processed the entire prompt once for warmup and three times for measurement. The table reports medians. The 16K control ran first at 791.1, 782.1 and 781.8 tokens/s, followed by fusion at 839.5, 847.7 and 848.9. At 32K, fusion ran first at 799.6, 809.7 and 815.5, followed by the control at 759.5, 762.4 and 761.8. Including generation, median request time fell from 26.34 to 24.65 seconds and from 48.56 to 45.99 seconds.

Both builds used Qwen4-35B-A3B UD-IQ4_XS, CPU-mapped per-layer embeddings, Flash Attention, 4,096-token batches and 2,048-token microbatches. The code prompt used b13044’s `ggml/src/ggml.c`. Startup and tokenization were excluded. All 16 requests processed fresh prompts with zero cache reuse and no speculation. All input hashes, 192 greedy token IDs and output text hashes matched the archived reference for each prompt, including warmups. These checks establish agreement on these inputs, one checkpoint and one Mac. They do not establish equivalence for every input, compiler or device.

## What changed

The [opt-in builder](../validation/gguf/build_fusion_v5.py) produces the previous [projection backend](QWEN4_PROJECTIONS.md), the new fusion backend and a separate profiling build. All three use the same llama.cpp b13044 server. The builder copies the source tree and checks source hashes before applying changes. It leaves the installed server and MetalPort defaults untouched.

- **[Projected gates](../validation/gguf/gated_projection.metal)** use a 64 × 64 tile. The kernel unpacks Q6_K weights, projects the input and applies the sigmoid gates while the tile is still in threadgroup memory. It keeps the FP32 accumulator and the original stream order. At 2,048 tokens, 2,048 features and four streams, this avoids writing and rereading a 64 MiB gate. I also tried 32 and 128 tokens per tile during screening.
- **[Residuals and RMS normalization](../validation/gguf/residual_norm.metal)** share a dispatch for either a four-stream update or a same-shape addition. The kernel saves the updated residual for later consumers, computes RMS from the same values and applies the learned weights. It avoids a separate read of the updated tensor. The reduction uses one group of threads per row and four FP32 elements per thread.
- **[Causal convolution](../validation/gguf/stream_conv.metal)** reads the strided projection directly and applies a four-tap filter and SiLU. For each channel, only the thread handling the first eight tokens reads and updates the three cached values. Later spans get their history from the current input. This avoids materializing a transposed history-plus-input buffer of about 64 MiB for 8,192 channels and 2,048 tokens.

These are logical transfers eliminated for eligible operations. The graph allocator may still reserve the memory. Selection uses graph structure, data types, layouts and consumer checks. A live intermediate, unsupported shape or unsafe overlap keeps the original implementation. The gate path also requires the Metal tensor API. The implementation does not change the quantization, attention mask, context length or sampling policy.

## Correctness and kernel timings

The [tensor comparison](../evidence/qwen4/iq4-fusion-tensors.json) covers 16 attention cases and 68 other tensors. The [new probes](../validation/gguf/fusion_probe.cpp) contribute 19 main outputs and 16 additional outputs, including residuals, retained intermediates and cache state. The probes restore the initial history before each convolution. They exercise odd lengths, short inputs, padded projections, separate cache destinations and reshapes that cross token boundaries. All 84 comparisons matched byte for byte. Debug counters confirmed the four fusion patterns ran.

The [timing harness](../validation/gguf/time_fusion.py) disables debug counters because they change command scheduling. It checks the hashes of both binaries against the verified builds, alternates their order over four rounds and verifies every output again. Times below are the median of four round medians, with 16 warmups and 65 timed calls per round. They include submission and synchronization. These [isolated timings](../evidence/qwen4/iq4-fusion-sustained.json) cannot be added up to predict full-model speed.

| Operation | Previous | Fused build | Time saved |
|---|---:|---:|---:|
| Four-stream gate, 2,048 tokens × 2,048 features | 2.151 ms | 1.215 ms | 43.5% |
| Four-stream residual and RMS, same shape | 2.338 ms | 1.800 ms | 23.0% |
| Plain residual add and RMS, same token and feature counts | 0.831 ms | 0.719 ms | 13.6% |
| Four-tap convolution, 2,048 tokens × 8,192 channels | 3.034 ms | 1.237 ms | 59.2% |
| Gate, 257 tokens × 1,024 features | 0.404 ms | 0.359 ms | 11.2% |
| Gate, 64 tokens × 1,024 features | 0.334 ms | 0.324 ms | 2.9% |

A shorter test with two warmups and eleven measurements gave noisy results on small operations. For example, the plain residual add initially took longer with fusion. It improved consistently in the longer test. One slowdown persisted across all four longer rounds. The 64-token, 192-feature gate dispatched only three threadgroups and rose from 0.249 to 0.296 ms. The final build keeps grids below 16 threadgroups on the previous path. The same test measured 0.249 and 0.248 ms after that change. The threshold is a conservative choice for this M5, and it has not been tuned for larger Macs.

## What remains to reach 1,000 tokens/s

At 16K, prompt processing needs to drop from about 19.33 to 16.38 seconds, a further **15.2%**. At 32K, it needs to drop from about 40.47 to 32.77 seconds, a further **19.0%**.

The [separate 32K profile](../evidence/qwen4/iq4-fusion-32k.json) sampled graphs 4, 8, 12 and 16. Dense projections accounted for 30.6% of sampled GPU time, expert projections 21.5%, Flash Attention 18.4% and Gated DeltaNet 7.5%. The group labeled `other` fell from 2,290 ms in the [preceding profile](../evidence/qwen4/iq4-projection-32k.json) to 1,684 ms. Fused operations are grouped by their leading operation, so some work moved between categories. Instrumentation changes command scheduling. These samples guide the next experiment and are excluded from the throughput numbers.

If these shares held for the full request, removing the entire remaining `other` category (16.6%) would still leave the 32K result short. The next candidates are the wide quantized QKV projection and the routed expert matrix multiplies. A useful test is to overlap unpacking the next weight tile with the current multiply, keeping the original accumulation order and validating the full tensors.

The [matrix multiplication follow-up](QWEN4_MATRIX.md) tests adjacent Q5_K weight groups and vectorized Q4_K expert unpacking against this build.

## Reproduce

Set `source_dir` to a clean [llama.cpp b13044 checkout](https://github.com/ggml-org/llama.cpp/tree/b13044), `release` to the extracted macOS ARM64 release and `model` to the first [verified UD-IQ4_XS shard](QWEN4_BENCHMARK.md#running-the-4k-and-16k-test). Use Xcode with Metal support, CMake and Ninja. Run from the repository root with a fresh output directory.

```sh
set -e
dir=.cache/qwen4-fusion
python3 -B -m validation.gguf.build_fusion_v5 --source "$source_dir" --release "$release" --out "$dir"
python3 -B -m validation.gguf.check_prefill --fusion "$dir" "$dir/tensors.json"
python3 -B -m validation.gguf.time_fusion "$dir" "$dir/tensors.json" "$dir/timings.json"

for mode in projection fusion; do
  python3 -B -m validation.gguf.orders --server "$dir/$mode/llama-server" --model "$model" \
    --cpu-ple --profile b4096+ub2048 --context 18432 --lengths 16384 --tokens 192 \
    --repeats 3 --out "$dir/orders-$mode.json"
done
python3 -B -m validation.gguf.prefill_trials --projection "$dir/orders-projection.json" \
  --fusion "$dir/orders-fusion.json" --output "$dir/orders-report.json"

for mode in fusion projection diagnostic; do
  runs=3
  if [ "$mode" = diagnostic ]; then runs=1; fi
  python3 -B -m validation.gguf.orders --server "$dir/$mode/llama-server" --model "$model" \
    --source-file "$source_dir/ggml/src/ggml.c" --cpu-ple --profile b4096+ub2048 \
    --context 34816 --lengths 32768 --tokens 192 --repeats "$runs" --out "$dir/code-$mode.json"
done
python3 -B -m validation.gguf.prefill_trials --projection "$dir/code-projection.json" \
  --fusion "$dir/code-fusion.json" --profile-log "$dir/code-diagnostic.log" \
  --output "$dir/code-report.json"
```

To test a different source file, pass the same sufficiently long UTF-8 text file to both builds. Keep the order, settings and input fixed when repeating measurements. The diagnostic run is optional. Skip it and omit `--profile-log` when testing another architecture or prompt length.
