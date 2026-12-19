# Qwen4 expert execution on Apple M5

Qwen4-35B-A3B processed **718 tokens/s at 16K** and **700 tokens/s at 32K** on a 10-core M5 MacBook Pro with 32 GB of unified memory. The new kernels saved 1.20 and 1.90 seconds respectively before the first generated token. This is an opt-in build of the llama.cpp b13044 Metal backend. The installed libraries and normal MetalPort defaults are unchanged.

## Paired long prompts

| Fresh input | Previous tokens/s | New tokens/s | Gain | First token, previous → new | Generation, previous → new |
|---|---:|---:|---:|---:|---:|
| [16,384 order-analysis tokens](../evidence/qwen4/iq4-moe-16k.json) | 682 | 718 | 5.3% | 24.03 → 22.83 s | 35.79 → 35.72 tokens/s |
| [32,768 source-code tokens](../evidence/qwen4/iq4-moe-32k.json) | 673 | 700 | 4.1% | 48.71 → 46.81 s | 34.55 → 34.43 tokens/s |

Both builds used the same server executable, verified UD-IQ4_XS weights, CPU-mapped per-layer embeddings, Flash Attention, batch of 4,096 and microbatch of 2,048. A single-request screen at 16K favored 2,048 over 1,024, 1,536 and 4,096. We reran the [previous implementation](QWEN4_PREFILL_V2.md) at the selected settings for the comparison. Each prompt starts from scratch with zero cached tokens and no speculation. The benchmark excludes model loading and tokenization.

Each cell is the median of three requests after one full warmup. At 16K the previous build ran first and measured 682, 680 and 684 tokens/s. The new build measured 715, 718 and 719. At 32K the new build ran first and measured 681, 700 and 705 tokens/s, followed by 671, 673 and 676 for the previous build. The code input is an excerpt of b13044's `ggml/src/ggml.c`. The full response took 28.18 seconds at 16K and 52.34 seconds at 32K, down from 29.36 and 54.24 seconds.

All 16 requests, including warmups, produced exactly the same 192 greedy token IDs and text as their respective references, including the earlier 1,024-microbatch runs. Decode throughput fell by less than 0.4% on both prompts. These small samples cover one Mac, one checkpoint and two inputs. They cannot establish quality or performance for every model.

## What would it take to reach 1,000 tokens/s?

At 32K, going from 700 to 1,000 tokens/s requires about **30% less prompt time**. Expert projections accounted for **18.9%** of sampled GPU time on the new build. If that share applied to the entire request and everything else stayed constant, removing their cost entirely would give about **864 tokens/s**. This is an estimate from four samples. The diagnostic build splits command buffers and changes scheduling, so its times are excluded from the paired measurements.

| Sampled graph | Expert projections | Dense projections | Flash attention | All groups |
|---|---:|---:|---:|---:|
| 4 | 538 ms | 776 ms | 466 ms | 2,620 ms |
| 8 | 539 ms | 780 ms | 573 ms | 2,772 ms |
| 12 | 541 ms | 787 ms | 705 ms | 2,951 ms |
| 16 | 548 ms | 795 ms | 799 ms | 3,103 ms |

The [32K report](../evidence/qwen4/iq4-moe-32k.json) stores these samples under `diagnostic_gpu_ms`. Dense projections accounted for 27.4% of sampled time and flash attention for 22.2%. Attention grew by 333 ms from the first to last sample while expert time grew by 10 ms. The next useful tests are to break down the dense projections by weight format and reduce repeated key and value reads across neighboring attention queries.

## What changed

During prompt processing, Qwen4 assigns each token to several experts. When several assignments use the same expert, we can unpack its weights once and use them for more rows. In a separate trace of the [previous build](QWEN4_PREFILL_V2.md) at a microbatch of 1,024, four samples contained 1,277,952 assignments per projection type. Grouping them by 64 instead of 32 would reduce the number of tiles from 57,171 to 38,976. This estimate counts tiles, including partially filled ones. It does not measure latency.

The new [Metal kernel](../validation/gguf/expert_tiles.metal) uses a [histogram](../validation/gguf/route.metal) to group up to 64 assignments per tile. Four 16-row matrix products share each block of unpacked weights. The kernel reads activations ahead of the synchronization barrier and skips empty groups of 16. Each assignment retains its original output slot, even if the same token selects the same expert twice. The order of independent rows can change. The arithmetic within each row, the quantized weights, the number of active experts and the FP32 accumulators stay the same.

The [build script](../validation/gguf/build_moe_v3.py) checks for the Metal tensor path, 16 KiB of threadgroup memory, IQ4_XS or Q4_K weights, aligned FP32 inputs, at least 256 tokens, and a reduction width of at least 512 divisible by 256. Requests for full FP32 input precision keep the previous path. The dispatch decision depends on operator properties and does not inspect model names or prompt contents. The previous route buffer bounds still cover every tile. No separate activation buffer is required.

## Operator checks

The [tensor results](../evidence/qwen4/iq4-moe-tensors.json) cover 111,332,459 FP32 values across 35 cases. All matched. Ten attention tests compare raw output bytes. The other 25 compare SHA-256 digests of the complete outputs after checking that every value is finite. The expert cases include padded ID strides, repeated and skipped assignments, output widths that leave an incomplete vector, and counts immediately below and above each 16-row boundary.

| Isolated operation, 1,024 tokens | Previous | New | Time saved |
|---|---:|---:|---:|
| IQ4_XS gate/up, uniform routing | 5.985 ms | 4.938 ms | 17.5% |
| IQ4_XS gate/up, skewed routing | 6.862 ms | 5.848 ms | 14.8% |
| IQ4_XS narrow projection, skewed routing | 3.703 ms | 3.142 ms | 15.2% |
| Q4_K down, uniform routing | 3.193 ms | 2.643 ms | 17.2% |
| Q4_K down, skewed routing | 3.674 ms | 3.087 ms | 16.0% |
| Q4_K, all tokens sent to one expert | 0.780 ms | 0.614 ms | 21.3% |

Each row reports the median of eleven synchronized calls after two warmups on synthetic data. The first five use 256 experts and eight assignments per token. In the skewed cases, three quarters of draws are restricted to the first eighth of experts. The last row uses 128 experts and a single assignment per token.

A separate activation packing pass and alternating shared buffers did not improve the best candidate. An early version regressed on a small 256-column projection when all assignments went to one expert. The final build leaves that case on the previous path (0.278 vs 0.279 ms). The 255-token fallback measured 0.282 vs 0.286 ms.

## Reproduce

Use a clean [llama.cpp b13044 checkout](https://github.com/ggml-org/llama.cpp/tree/b13044), matching macOS ARM64 release, CMake, Ninja and Xcode with Metal support. Set `source_dir` and `release` to those directories and `model` to the [first verified GGUF shard](QWEN4_BENCHMARK.md#running-the-4k-and-16k-test). Run from the MetalPort root. Choose a new build directory for each experiment.

```sh
set -e
dir=.cache/qwen4-moe
python3 -B -m validation.gguf.build_moe_v3 --source "$source_dir" --release "$release" --out "$dir"
python3 -B -m validation.gguf.check_prefill --moe "$dir" "$dir/tensors.json"

for mode in optimized moe; do
  python3 -B -m validation.gguf.orders --server "$dir/$mode/llama-server" --model "$model" \
    --cpu-ple --profile b4096+ub2048 --context 18432 --lengths 16384 --tokens 192 \
    --repeats 3 --out "$dir/orders-$mode.json"
done
python3 -B -m validation.gguf.prefill_trials --optimized "$dir/orders-optimized.json" \
  --moe "$dir/orders-moe.json" --output "$dir/orders-report.json"

for mode in moe optimized diagnostic; do
  repeats=3
  if [ "$mode" = diagnostic ]; then repeats=1; fi
  python3 -B -m validation.gguf.orders --server "$dir/$mode/llama-server" --model "$model" \
    --cpu-ple --profile b4096+ub2048 --context 34816 --lengths 32768 \
    --source-file "$source_dir/ggml/src/ggml.c" --tokens 192 --repeats "$repeats" \
    --out "$dir/code-$mode.json"
done
python3 -B -m validation.gguf.prefill_trials --optimized "$dir/code-optimized.json" \
  --moe "$dir/code-moe.json" --profile-log "$dir/code-diagnostic.log" --output "$dir/code-report.json"
```
