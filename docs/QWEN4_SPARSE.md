# Packed sparse attention on M5

On a 10-core M5 MacBook Pro with 32 GB of unified memory, Qwen4-35B-A3B UD-IQ4_XS processed **894 tokens/s at 16K** and **868 tokens/s at 32K**. Carrying mask values with selected key indices and halving shared memory for the merge saved 1.3–4.7% in isolated attention tests. Full-prompt throughput rose by 0.6% and 1.3% over fresh controls. The 1,000 tokens/s goal remains open.

## Fresh prompts

| Prompt | Dense tile control | Packed attention | Gain | Time to first token | Generation |
|---|---:|---:|---:|---:|---:|
| 16,384 order-analysis tokens | 888.8 tokens/s | 894.3 tokens/s | 0.6% | 18.44 → 18.32 s | 35.98 → 35.73 tokens/s |
| 32,768 code tokens | 856.7 tokens/s | 867.8 tokens/s | 1.3% | 38.26 → 37.77 s | 34.57 → 34.77 tokens/s |

Each row uses the median of six timed requests per build, pooling the two run orders. Both builds used the same b13044 server, verified GGUF shards, CPU-mapped per-layer embeddings, Flash Attention, 4,096-token batches and 2,048-token microbatches. The code prompt came from b13044’s `ggml/src/ggml.c`. Each server processed the full prompt once for warmup and three times for measurement. Startup and tokenization are excluded. All 32 requests, including warmups, used zero cached tokens and no speculation. The input hash, 192 greedy token IDs and output text hash matched the archived reference for every request.

| Run order | Control samples in tokens/s | Packed samples in tokens/s |
|---|---|---|
| [16K, control first](../evidence/qwen4/iq4-packed-16k.json) | 893.0, 880.2, 881.9 | 892.7, 896.0, 896.9 |
| [32K, packed first](../evidence/qwen4/iq4-packed-32k.json) | 858.2, 857.2, 856.2 | 852.2, 868.3, 868.7 |
| [16K, packed first](../evidence/qwen4/iq4-packed-16k-reverse.json) | 887.0, 890.6, 892.7 | 896.3, 881.9, 887.5 |
| [32K, control first](../evidence/qwen4/iq4-packed-32k-reverse.json) | 842.7, 851.2, 859.1 | 867.4, 866.6, 868.1 |

At 16K the direction changed when the order reversed. At 32K both run orders favored the packed build, though individual timings overlapped. Decode speed changed in opposite directions at the two lengths. These measurements cover two prompts on one model and one Mac. They cannot establish identical quality or a consistent speedup across models.

## What changed

The [builder](../validation/gguf/build_sparse_v9.py) starts from the [dense tile build](QWEN4_TILES.md) and changes how the b13044 Metal backend moves data through sparse attention. The installed server and MetalPort defaults stay unchanged.

1. **Carry the bias with each selected key.** The prepass still takes the same finite mask entries in the same order and enforces the same capacity. Each 32-bit entry now holds a 16-bit row number and the original 16 bits of its half-precision mask value. This avoids a second scattered read from the mask. The [consumer](../validation/gguf/sparse_packed.metal) checks for the exact padding word `-1` because a negative bias sets the sign bit. Both the local index buffer and its overflow path use the same representation.
2. **Calculate addresses once per selected row.** Each SIMD lane computes a key offset and a value offset before the score and value loops. The other lanes obtain them by shuffle. The host selects packing only when the final dispatch uses eight heads, the mask has at most 65,535 keys and the byte offsets fit in 32 bits. Wider caches retain plain indices and 64-bit address arithmetic. The prepass and attention kernel share the host decision.
3. **Exchange four heads at a time.** The [merge](../validation/gguf/sparse_exchange.metal) reuses the same shared memory for both halves of the eight-head result. For four SIMD groups the allocation falls from 16,512 to 8,256 bytes per threadgroup. The eight-head kernel initializes results in registers and synchronizes when exchanging partial results. It keeps the same FP32 reduction tree, scaling and output store.

The path inherits the checks for 256-wide FP16 keys and values, a shared sparse mask, at least 256 queries, capacity of at least 1,024 and a multiple of eight query heads per KV head. The shape checks are independent of model name. No keys are pruned beyond the existing sparse selection. Quantization, expert routing, context and generation settings are unchanged.

## Operator measurements

| Queries | Keys | Capacity | Layout | Control | Packed | Time saved |
|---:|---:|---:|---|---:|---:|---:|
| 1,024 | 16,384 | 2,051 | 16 heads, 2 KV heads | 23.551 ms | 22.766 ms | 3.3% |
| 2,048 | 12,288 | 2,048 | 16 heads, 2 KV heads, interleaved | 42.578 ms | 42.005 ms | 1.3% |
| 257 | 2,048 | 1,025 | 32 heads, 2 KV heads, two streams | 9.642 ms | 9.246 ms | 4.1% |
| 512 | 32,768 | 2,048 | 16 heads, 2 KV heads, interleaved | 13.912 ms | 13.254 ms | 4.7% |

The [timing harness](../validation/gguf/time_fusion.py) alternated build order over [four rounds](../evidence/qwen4/iq4-packed-timings.json). Each value is the median of four round medians with four warmups and 15 synchronized measurements per round. The slowest packed round beat the fastest control round for each shape. The closest separation was only 0.048 ms. The harness checks the library hashes and the final output of each timed shape in every round against both verified builds.

[All 132 tensor checks](../evidence/qwen4/iq4-packed-tensors.json) matched byte for byte. These include 24 [attention cases](../validation/gguf/sparse_probe.cpp) and 108 other outputs. The diagnostic verified eight dispatches for each of seven eligible graphs and none for the 17 other graphs. Tests cover the 65,535 and 65,536 key boundary, negative biases, fully masked rows, overflow of the local index buffer, partial blocks, multiple streams, per-head masks and score caps.

Splitting the value accumulation across columns or heads required extra reads and slowed the initial tests. Bitset compaction gave mixed results. We kept the existing ordered scan and changed the entries it produces.

## Remaining gap to 1,000 tokens/s

The median prompt time would need to fall by another **1.94 seconds at 16K** (10.6%) and **4.99 seconds at 32K** (13.2%). The [32K diagnostic](../evidence/qwen4/iq4-packed-32k.json) recorded 320 packed attention dispatches across its warmup and repeat, each with capacity 2,051. Both responses matched the reference.

Across sampled graphs 4, 8, 12 and 16, command buffers labeled `FLASH_ATTN_EXT` went from 1,868 ms in the [archived tile profile](../evidence/qwen4/iq4-tiles-32k.json) to 1,767 ms here, a 5.4% decrease. Profiling changes scheduling and groups work by the first operation in each command buffer. These totals are excluded from the throughput comparison.

Attention accounted for 18.6% of sampled time and dense matrix multiplication for 29.6%. If those shares held across the 32K request, hitting the target through attention alone would require removing about 71% of its remaining time. Dense projections and the operations grouped into `other` (29.9%) merit closer profiling.

A [follow-up GPU trace](QWEN4_STAGING.md) identifies the largest cost inside `other` and measures two optimizations against this packed build.

## Reproduce

Use a clean [b13044 source tree](https://github.com/ggml-org/llama.cpp/tree/b13044) for `source_dir`, the extracted macOS ARM64 release for `release` and the first [verified UD-IQ4_XS shard](QWEN4_BENCHMARK.md#running-the-4k-and-16k-test) for `model`. Use Xcode with Metal support, CMake and Ninja. Run from the repository root with an unused output directory.

```sh
set -e
dir=.cache/qwen4-packed
python3 -B -m validation.gguf.build_sparse_v9 --source "$source_dir" --release "$release" --out "$dir"
python3 -B -m validation.gguf.check_prefill --packed "$dir" "$dir/tensors.json"
python3 -B -m validation.gguf.time_fusion --packed "$dir" "$dir/tensors.json" "$dir/timings.json"

run_prompt() {
  label=$1
  mode=$2
  repeats=$3
  shift 3
  python3 -B -m validation.gguf.orders --server "$dir/$mode/llama-server" --model "$model" \
    --cpu-ple --profile b4096+ub2048 --tokens 192 --repeats "$repeats" \
    --out "$dir/$label-$mode.json" "$@"
}

for mode in tiles packed; do
  run_prompt orders "$mode" 3 --context 18432 --lengths 16384
done
for mode in packed tiles; do
  run_prompt code "$mode" 3 --context 34816 --lengths 32768 --source-file "$source_dir/ggml/src/ggml.c"
done
for mode in packed tiles; do
  run_prompt orders-reverse "$mode" 3 --context 18432 --lengths 16384
done
for mode in tiles packed; do
  run_prompt code-reverse "$mode" 3 --context 34816 --lengths 32768 --source-file "$source_dir/ggml/src/ggml.c"
done
run_prompt code diagnostic 1 --context 34816 --lengths 32768 --source-file "$source_dir/ggml/src/ggml.c"

for label in orders code orders-reverse code-reverse; do
  set --
  if [ "$label" = code ]; then set -- --profile-log "$dir/code-diagnostic.log"; fi
  python3 -B -m validation.gguf.prefill_trials --tiles "$dir/$label-tiles.json" \
    --packed "$dir/$label-packed.json" --output "$dir/$label-report.json" "$@"
done
```

The diagnostic is optional. Omit its run and the line that adds `--profile-log` for other architectures or prompt lengths. For each length and build, combine the two lists of `panels[0].samples` and take the median of each metric across all six measurements. Exclude the warmups.
