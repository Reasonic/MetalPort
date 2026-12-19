# Shared expert routing and fused SwiGLU on M5

On a 10-core M5 MacBook Pro with 32 GB of unified memory, Qwen4-35B-A3B UD-IQ4_XS processed **866 tokens/s at 16K** and **839 tokens/s at 32K**. Combining two expert projections with their activation cut the time for that operation by 13–16% on two large IQ4_XS tests. Full-prompt throughput rose by **1.7–2.1%**. This is an opt-in llama.cpp experiment. The installed server and MetalPort defaults are unchanged.

## Fresh prompts

| Prompt | Previous matrix build | Paired build | Gain | Time to first token | Generation |
|---|---:|---:|---:|---:|---:|
| [16,384 order-analysis tokens](../evidence/qwen4/iq4-pair-16k.json) | 851.4 tokens/s | 866.2 tokens/s | 1.7% | 19.25 → 18.92 s | 35.80 → 35.78 tokens/s |
| [32,768 code tokens](../evidence/qwen4/iq4-pair-32k.json) | 821.3 tokens/s | 838.8 tokens/s | 2.1% | 39.91 → 39.08 s | 34.85 → 34.88 tokens/s |

Both builds used the same b13044 server, verified GGUF shards, CPU-mapped per-layer embeddings, Flash Attention, 4,096-token batches and 2,048-token microbatches. The code prompt came from b13044’s `ggml/src/ggml.c`. Startup and tokenization are excluded. Each build ran one warmup and three timed requests per prompt. Every request processed the full prompt with zero cached tokens and no speculative decoding. All 16 requests, including warmups, matched the corresponding archived prompt hash, 192 greedy token IDs and output text hash.

- At 16K the previous build ran first at 852.2, 846.7 and 851.4 tokens/s. The paired build ran at 865.2, 868.5 and 866.2. Median time including generation fell from 24.60 to 24.21 seconds.
- At 32K the paired build ran first at 827.5, 838.8 and 842.2 tokens/s. The previous build ran at 820.9, 825.9 and 821.3. Median time including generation fell from 45.39 to 44.55 seconds.

The slowest paired run exceeded the fastest control at both lengths. The smallest separation at 32K was only 1.6 tokens/s. With three measurements per build and length, machine load and run order could still influence a difference this small. Generation speed was essentially unchanged.

## How the kernel works

The [builder](../validation/gguf/build_pair_v7.py) creates two versions of the llama.cpp b13044 Metal backend. Both include the [previous dense and expert optimizations](QWEN4_MATRIX.md). The new version recognizes adjacent gate and up projections followed by SwiGLU. Both projections must use the same activations and expert IDs. The check also requires matching contiguous IQ4_XS or Q4_K weights, compatible layouts, default precision, no extra consumers and no exposed intermediate results. It runs on the Metal tensor path for batches of at least 256 tokens with input width at least 512 and divisible by 256. Unsupported graphs keep the previous path. Selection is independent of the model name.

The [paired kernel](../validation/gguf/expert_pair.metal) builds the routing map once. Each tile computes 32 gate and 32 up columns together, keeps the same 32-wide FP32 accumulation steps and applies SwiGLU in threadgroup memory. It writes only the final result. For 2,048 tokens, eight assignments and 512 output features, each intermediate holds 32 MiB. Avoiding two writes and two reads removes **128 MiB of logical traffic** per eligible layer and microbatch. Actual DRAM traffic depends on caching, and the graph allocator can still reserve the intermediate buffers.

Each packed IQ4_XS byte indexes a 512-byte table of signed pairs generated from the pinned nonlinear codebook. The two values share the original scale. Q4_K uses the existing unpacker. Quantization, expert selection and context length are unchanged.

## Isolated expert timings

| Gate + up + SwiGLU | Previous | Paired | Time saved |
|---|---:|---:|---:|
| IQ4_XS, skewed routing | 9.455 ms | 8.233 ms | 12.9% |
| IQ4_XS, uniform routing | 9.221 ms | 7.711 ms | 16.4% |
| Q4_K, uniform routing | 1.916 ms | 1.653 ms | 13.7% |
| IQ4_XS, padded IDs and uneven output width | 0.377 ms | 0.305 ms | 19.2% |

The first two cases use 2,048 tokens, 2,048 → 512 features and eight assignments per token across 256 experts. Q4_K uses 1,024 tokens, 1,024 → 768 features and four assignments across 64 experts. The last case uses 513 tokens, 768 → 259 features and four assignments across 32 experts.

The [timing harness](../validation/gguf/time_fusion.py) alternated build order over [four rounds](../evidence/qwen4/iq4-pair-timings.json). Each cell is the median of four round medians, each with 16 warmups and 65 synchronized measurements. For all four cases the slowest paired round beat the fastest control round. These tests measure the combined operation, so they cannot attribute the gain to the table, shared routing or fusion individually.

## Correctness checks

All [110 tensor checks](../evidence/qwen4/iq4-pair-tensors.json) matched byte for byte across the two builds, including 16 attention cases. The [new tests](../validation/gguf/pair_probe.cpp) cover seven eligible graphs and eight fallbacks. They include repeated and skipped assignments, a single active expert, padded IDs, tail columns, short inputs, mixed weight types, mismatched routes or activations, other consumers, a visible gate output and GeGLU. The eligible tests produced 91 paired dispatches across 13 executions each. These operator tests use synthetic inputs. Full-model evidence covers two prompts on one Mac, so identical outputs elsewhere remain unverified.

## Remaining gap to 1,000 tokens/s

At the measured medians, 16K needs **2.53 seconds less prompt time** (13.4%), and 32K needs **6.30 seconds less** (16.1%). The [32K diagnostic](../evidence/qwen4/iq4-pair-32k.json) recorded 1,248 paired dispatches across one warmup and one repeat. Of these, 1,170 processed 2,048 tokens and 78 processed 2,044. All used width 512. Both diagnostic responses also matched the archived greedy output.

The diagnostic samples command buffers for graphs 4, 8, 12 and 16. It changes scheduling and is excluded from the throughput table. Each buffer is labeled by its first operation, and adjacent fusions can share a buffer. Compared with the [earlier matrix profile](../evidence/qwen4/iq4-matrix-32k.json), time labeled `MUL_MAT_ID` fell from 2,175 to 783 ms while `other` rose from 1,662 to 2,840 ms. Together these categories fell from 3,837 to 3,623 ms. They include unrelated work, so neither difference isolates the expert kernel.

Dense matrix multiplication accounted for 30.8% of sampled GPU time and Flash Attention for 19.0%. Both are candidates for further work. If those shares hold over the full 32K request, meeting the target through those two paths alone would require cutting their combined time by about a third.

The [dense projection follow-up](QWEN4_TILES.md) uses this backend as its control. It measures both run orders at 16K.

## Reproduce

Set `source_dir` to a clean [b13044 source tree](https://github.com/ggml-org/llama.cpp/tree/b13044), `release` to the extracted macOS ARM64 release and `model` to the first [verified UD-IQ4_XS shard](QWEN4_BENCHMARK.md#running-the-4k-and-16k-test). Use Xcode with Metal support, CMake and Ninja. Start with an unused output directory from the repository root.

```sh
set -e
dir=.cache/qwen4-pair
python3 -B -m validation.gguf.build_pair_v7 --source "$source_dir" --release "$release" --out "$dir"
python3 -B -m validation.gguf.check_prefill --pair "$dir" "$dir/tensors.json"
python3 -B -m validation.gguf.time_fusion --pair "$dir" "$dir/tensors.json" "$dir/timings.json"

for mode in matrix pair; do
  python3 -B -m validation.gguf.orders --server "$dir/$mode/llama-server" --model "$model" \
    --cpu-ple --profile b4096+ub2048 --context 18432 --lengths 16384 --tokens 192 \
    --repeats 3 --out "$dir/orders-$mode.json"
done
python3 -B -m validation.gguf.prefill_trials --matrix "$dir/orders-matrix.json" \
  --pair "$dir/orders-pair.json" --output "$dir/orders-report.json"

for mode in pair matrix diagnostic; do
  runs=3
  if [ "$mode" = diagnostic ]; then runs=1; fi
  python3 -B -m validation.gguf.orders --server "$dir/$mode/llama-server" --model "$model" \
    --source-file "$source_dir/ggml/src/ggml.c" --cpu-ple --profile b4096+ub2048 \
    --context 34816 --lengths 32768 --tokens 192 --repeats "$runs" --out "$dir/code-$mode.json"
done
python3 -B -m validation.gguf.prefill_trials --matrix "$dir/code-matrix.json" \
  --pair "$dir/code-pair.json" --profile-log "$dir/code-diagnostic.log" \
  --output "$dir/code-report.json"
```

The diagnostic step is optional. Skip it and omit `--profile-log` when testing another architecture or prompt length.
