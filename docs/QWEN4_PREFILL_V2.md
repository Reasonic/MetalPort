# Long-prompt processing on the M5, second pass

Qwen4-35B-A3B read a fresh 16K prompt at **678 tokens/s** on a 10-core Apple M5 with 32 GB of memory. The first token arrived 1.32 seconds sooner than with the [previous grouped attention kernel](QWEN4_PREFILL.md). This opt-in build changes the llama.cpp Metal backend. The installed llama.cpp release and normal MetalPort runtime are unchanged.

## Paired measurements

We rebuilt both backends from llama.cpp b13044 and used the same server binary and [UD-IQ4_XS weights](QWEN4_BENCHMARK.md#running-the-4k-and-16k-test). Each server ran alone on the same Mac. The test uses one full warmup and three measured requests per input and build. Each entry is the median for that metric. Startup and tokenization are outside the timed request. Each prompt is fresh, with no reuse, speculation or context shifting. All requests ask for 192 greedy tokens.

| Prompt | Metal backend | First token | Input tokens/s | Generated tokens/s | Complete response |
|---|---|---:|---:|---:|---:|
| 16,384 tokens, orders | Previous | 25.50 s | 642 | 35.77 | 30.84 s |
| 16,384 tokens, orders | Optimized | 24.18 s | 678 | 35.84 | 29.51 s |
| 32,768 tokens, code | Previous | 52.75 s | 621 | 34.63 | 58.26 s |
| 32,768 tokens, code | Optimized | 49.19 s | 666 | 34.88 | 54.69 s |

The [16K measurements](../evidence/qwen4/iq4-prefill-v2.json) ran the previous backend first. Its individual first-token times were 25.36, 25.50 and 25.52 seconds. The new build took 24.31, 24.18 and 24.14 seconds. The previous build recorded 27.06 seconds in the original study, so this comparison uses the fresh control. First-token latency fell **5.2%** and prompt throughput increased **5.5%**.

The [32K code test](../evidence/qwen4/iq4-prefill-v2-source.json) reversed the run order. It used an excerpt of the b13044 source file `ggml/src/ggml.c`. The first token arrived **3.56 seconds sooner** and prompt throughput increased **7.2%**. Generation speed changed by less than 1% in each comparison. All 16 responses, including warmups, matched the reference text and token IDs for their respective inputs. These are small, sequential samples on one Mac.

## What improved

The diagnostic build separated operations into command buffers during a dedicated 16K request on the previous backend. In the last sampled graph, attention took 407 ms, expert projections 371 ms, Q8_0 and Q5_K dense projections together 336 ms, and recurrent attention 140 ms. Splitting the graph changes scheduling, so the diagnostic durations are excluded from the timing table.

- **Sparse attention.** The kernel schedules eight neighboring queries together across groups of four heads. It keeps only the softmax merge statistics and partial output in shared memory. For four SIMD groups with 256-wide heads, the allocation fell from 29,184 to 16,512 bytes. An early exit handles an incomplete final group of eight queries.
- **Recurrent attention.** The [Gated DeltaNet kernel](../validation/gguf/delta_rows.metal) processes four independent state rows together, sharing each query, key, gate and beta load while preserving the per-row arithmetic order. It applies to 128-wide states with scalar gates, at least 32 input tokens, one state snapshot and no replay. The previous path handles other configurations.
- **Dense projections.** Q8_0 and Q5_K already supply complete 32-column tiles. A vector store writes 16 dequantized values to shared memory together. The original row-boundary checks and dynamic reduction length remain in place. The isolated gains were small and varied by shape.

The [operation tests](../evidence/qwen4/iq4-prefill-v2-tensors.json) compared 63,546,191 FP32 values across 25 cases. The ten [sparse attention checks](../validation/gguf/sparse_probe.cpp) compare raw output bytes. The other [15 cases](../validation/gguf/prefill_probe.cpp) compare SHA-256 digests of every output byte, including recurrent states. All passed. The largest sparse attention test fell from 40.17 to 33.07 ms and the 1,024-token recurrent test from 4.26 to 3.06 ms. The Q5_K projection fell from 5.30 to 5.10 ms, while the narrow Q8_0 projection rose from 0.693 to 0.699 ms. Attention uses seven timed calls after one warmup. Other operations use eleven timed calls after two warmups.

The [build script](../validation/gguf/build_prefill_v2.py) selects paths by tensor layout and operator settings. We tested one model end to end. Other models, GPUs and compiler versions still need validation. The combined measurement cannot assign the whole gain to any one change.

The IQ4_XS expert path stays unchanged. Sharing a lookup table via SIMD shuffles, staging alternating tiles and widening the reduction tiles to 64 or 128 columns failed to improve both expert projections. The 128-column variant took about 11.1 ms in the synthetic gate/up projection versus 6.0 ms with the original size. The existing expert implementation remains a substantial cost.

## Reproduce

Use a clean [b13044 checkout](https://github.com/ggml-org/llama.cpp/tree/b13044), the corresponding ARM64 release, CMake, Ninja and macOS command line tools. Set `source_dir` to the checkout root, `release` to the folder containing the official server and libraries, and `model` to the first verified weight shard. Run from the MetalPort root with a fresh output directory.

```sh
dir=.cache/qwen4-prefill-v2
python3 -B -m validation.gguf.build_prefill_v2 --source "$source_dir" --release "$release" --out "$dir"
python3 -B -m validation.gguf.check_prefill "$dir" "$dir/tensors.json"
```

After checking the outputs, use `"$dir/optimized/llama-server"` with the [previous launch options](QWEN4_PREFILL.md#try-it-on-a-mac). For the paired benchmarks, stop any running server and use these commands.

```sh
for mode in grouped optimized; do
  python3 -B -m validation.gguf.orders --server "$dir/$mode/llama-server" --model "$model" \
    --cpu-ple --profile b3072+ub1024 --lengths 16384 --tokens 192 --repeats 3 \
    --out "$dir/orders-$mode.json" || break
done
for mode in optimized grouped; do
  python3 -B -m validation.gguf.orders --server "$dir/$mode/llama-server" --model "$model" \
    --cpu-ple --profile b3072+ub1024 --context 34816 --lengths 32768 \
    --source-file "$source_dir/ggml/src/ggml.c" --tokens 192 --repeats 3 \
    --out "$dir/code-$mode.json" || break
done
for task in orders code; do
  python3 -B -m validation.gguf.prefill_trials --grouped "$dir/$task-grouped.json" \
    --optimized "$dir/$task-optimized.json" --output "$dir/$task-report.json" || break
done
```

For a separate operation profile, run the orders command with `mode=diagnostic` and pass its log to the validator with `--profile-log`. Use the first 16K prompt for profiling. The instrumented server samples four of the first sixteen large graphs.
