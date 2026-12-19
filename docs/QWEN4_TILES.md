# Dense projection scheduling on M5

Qwen4-35B-A3B UD-IQ4_XS reached **880 tokens/s at 16K** and **850 tokens/s at 32K** on a 10-core M5 MacBook Pro with 32 GB of unified memory. Changing the order of dense matrix tiles and unpacking Q5_K blocks in four steps improved full-prompt throughput by **0.7% and 1.0%** over a fresh paired expert control. These are small gains. The implementation remains opt-in and leaves the installed server and MetalPort defaults unchanged.

## Fresh prompts

| Prompt | Measured runs per build | Previous build | New tiles | Gain | Time to first token | Generation |
|---|---:|---:|---:|---:|---:|---:|
| 16,384 order-analysis tokens | 6 | 873.9 tokens/s | 880.1 tokens/s | 0.7% | 18.75 → 18.62 s | 35.78 → 35.72 tokens/s |
| 32,768 code tokens | 3 | 841.8 tokens/s | 850.3 tokens/s | 1.0% | 38.93 → 38.55 s | 34.40 → 34.49 tokens/s |

Both builds used the same b13044 server, verified GGUF shards, CPU-mapped per-layer embeddings, Flash Attention, 4,096-token batches and 2,048-token microbatches. The code prompt came from b13044’s `ggml/src/ggml.c`. Each server processed the entire prompt once for warmup and three times for measurement. Startup and tokenization are excluded. All 24 requests, including warmups, used zero cached tokens and no speculation. Each matched the archived input hash, 192 greedy token IDs and output text hash for that prompt.

- [16K, control first](../evidence/qwen4/iq4-tiles-16k.json). The control measured 880.7, 875.2 and 867.2 tokens/s. The new build measured 876.2, 880.3 and 889.4.
- [32K, new build first](../evidence/qwen4/iq4-tiles-32k.json). The new build measured 845.8, 850.3 and 855.3 tokens/s. The control measured 836.9, 841.8 and 843.2.
- [16K, new build first](../evidence/qwen4/iq4-tiles-16k-reverse.json). The new build measured 884.0, 872.7 and 879.8 tokens/s. The control measured 874.4, 873.3 and 871.0.

The 16K row pools the six timed samples per build before taking medians. Both run orders favored the new build, with overlapping individual timings. At 32K the slowest new run beat the fastest control by 2.6 tokens/s, but only one run order was tested. Generation was essentially unchanged. These results cover one model, two prompts and one Mac. They do not establish quality or speed on other inputs or hardware.

## How it works

The [opt-in builder](../validation/gguf/build_tiles_v8.py) starts with the [paired expert backend](QWEN4_EXPERT_PAIR.md) and changes the dense matrix multiplication shader in a source-verified llama.cpp b13044 tree. Both builds use the same expert routing, attention, precision and checkpoint. Two changes apply by tensor type and shape, independently of the model name.

- **Tile order.** Neighboring threadgroups work across output features for one tile of input tokens. This gives the GPU more opportunity to reuse the same activations from cache. The new order covers Q5_K and Q8_0 weights with FP32 input on the Metal tensor path, at least 1,024 input features, 512 output features and 512 tokens. The shader converts the original grid to a linear index, then uses quotient and remainder to visit every output tile exactly once. It keeps the original order for grids exceeding a 32-bit index. The grid size, batch indexing, accumulation order and bounds checks stay the same.
- **Q5_K unpacking.** The compiler can see all four 64-weight slices of a 256-weight block together. Each slice still feeds the same multiply and FP32 accumulator in order. This applies to the existing [paired loader](../validation/gguf/dense_pair.metal) at 512 or more input features, 128 or more output features and 256 or more tokens. It needs no additional threadgroup storage.

## Isolated results

| Weight format | Tokens | Input → output features | Paired control | New tiles | Time saved |
|---|---:|---:|---:|---:|---:|
| Q5_K | 2,048 | 2,048 → 12,288 | 8.574 ms | 8.138 ms | 5.1% |
| Q5_K | 1,024 | 2,048 → 4,096 | 1.602 ms | 1.547 ms | 3.5% |
| Q5_K | 2,044 | 1,024 → 513 | 0.436 ms | 0.418 ms | 4.1% |
| Q8_0 | 2,048 | 4,096 → 2,048 | 3.210 ms | 2.987 ms | 6.9% |
| Q8_0 | 2,048 | 2,048 → 8,192 | 5.891 ms | 5.734 ms | 2.7% |
| Q8_0 | 2,048 | 2,048 → 512 | 0.661 ms | 0.602 ms | 9.0% |

The [timing harness](../validation/gguf/time_fusion.py) alternated build order over [four rounds](../evidence/qwen4/iq4-tiles-timings.json). Each number is the median of the four round medians, with 16 warmups and 65 synchronized measurements per round. On each of the six shapes above, the slowest new round beat the fastest control round. The eight other cases changed by less than 1% in either direction. These include shapes that retain the original order.

[All 124 tensor checks](../evidence/qwen4/iq4-tiles-tensors.json) matched byte for byte. The [14 new dense cases](../validation/gguf/prefill_probe.cpp) use distinct weight rows. They include partially filled tiles, two batches with padded activations and sizes just below the dispatch cutoffs. The harness verifies the library hashes and rechecks each timed tensor against both builds. The original 110 checks also matched the archived paired results.

## Experiments left out

Reordering a narrow 8,192 → 260 projection slowed it down in the initial screen. That shape retains the old order. Grouping several token tiles at a time, double buffering, an alternative Q8_0 unpacker and fixed-size attention loops failed to show a consistent advantage across the tested shapes. Changing the spacing of adjacent sparse queries also gave mixed results. The attention kernel stays unchanged.

## Remaining gap

At these medians, 1,000 tokens/s requires cutting prompt processing by another **2.23 seconds at 16K** (12.0%) and **5.77 seconds at 32K** (15.0%). The [32K diagnostic](../evidence/qwen4/iq4-tiles-32k.json) sampled graphs 4, 8, 12 and 16. Compared with the [archived paired profile](../evidence/qwen4/iq4-pair-32k.json), command buffers labeled `MUL_MAT` fell from 3,017 to 2,825 ms, a 6.4% reduction. Flash Attention stayed around 1,868 ms. The diagnostic recorded 1,248 paired expert dispatches across the warmup and repeat. Both generated responses matched the reference.

Profiling changes scheduling and groups buffers by their first operation. The totals guide optimization and are excluded from throughput measurements. Dense multiplication and attention accounted for 29.3% and 19.4% of sampled time. If those shares hold over the request, reaching the 32K target through those two paths alone would require cutting their combined time by roughly 31%.

The [sparse attention follow-up](QWEN4_SPARSE.md) uses this backend as its control and measures both run orders at both lengths.

## Reproduce

Use a clean [b13044 source tree](https://github.com/ggml-org/llama.cpp/tree/b13044) for `source_dir`, the extracted macOS ARM64 release for `release` and the first [verified UD-IQ4_XS shard](QWEN4_BENCHMARK.md#running-the-4k-and-16k-test) for `model`. Use Xcode with Metal support, CMake and Ninja. Run from the repository root with an unused output directory.

```sh
set -e
dir=.cache/qwen4-tiles
python3 -B -m validation.gguf.build_tiles_v8 --source "$source_dir" --release "$release" --out "$dir"
python3 -B -m validation.gguf.check_prefill --tiles "$dir" "$dir/tensors.json"
python3 -B -m validation.gguf.time_fusion --tiles "$dir" "$dir/tensors.json" "$dir/timings.json"

run_prompt() {
  label=$1
  mode=$2
  repeats=$3
  shift 3
  python3 -B -m validation.gguf.orders --server "$dir/$mode/llama-server" --model "$model" \
    --cpu-ple --profile b4096+ub2048 --tokens 192 --repeats "$repeats" \
    --out "$dir/$label-$mode.json" "$@"
}

for mode in pair tiles; do
  run_prompt orders "$mode" 3 --context 18432 --lengths 16384
done
for mode in tiles pair; do
  run_prompt code "$mode" 3 --context 34816 --lengths 32768 --source-file "$source_dir/ggml/src/ggml.c"
done
for mode in tiles pair; do
  run_prompt reverse "$mode" 3 --context 18432 --lengths 16384
done
run_prompt code diagnostic 1 --context 34816 --lengths 32768 --source-file "$source_dir/ggml/src/ggml.c"

for label in orders reverse; do
  python3 -B -m validation.gguf.prefill_trials --pair "$dir/$label-pair.json" \
    --tiles "$dir/$label-tiles.json" --output "$dir/$label-report.json"
done
python3 -B -m validation.gguf.prefill_trials --pair "$dir/code-pair.json" \
  --tiles "$dir/code-tiles.json" --profile-log "$dir/code-diagnostic.log" \
  --output "$dir/code-report.json"
```

The diagnostic is optional. Omit its run and the `--profile-log` argument for other architectures or lengths.
