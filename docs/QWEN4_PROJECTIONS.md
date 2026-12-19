# Qwen4 long prompts on M5 with dense projections and sparse attention

Qwen4-35B-A3B processed **786 tokens/s at 16K** and **760 tokens/s at 32K** using the UD-IQ4_XS checkpoint on a 10-core M5 MacBook Pro with 32 GB of unified memory. This opt-in llama.cpp b13044 build reduced the wait for the first token by 2.12 seconds and 3.34 seconds respectively. It leaves normal MetalPort defaults and installed libraries unchanged.

The [fusion follow-up](QWEN4_FUSION.md) tested this backend against fused projections, normalization and convolution on the same inputs.

## Paired measurements

| Fresh prompt | MoE control | New build | Throughput gain | First token | Generation |
|---|---:|---:|---:|---:|---:|
| [16,384 order-analysis tokens](../evidence/qwen4/iq4-projection-16k.json) | 713 tokens/s | 786 tokens/s | 10.2% | 22.97 → 20.85 s | 35.89 → 35.69 tokens/s |
| [32,768 source-code tokens](../evidence/qwen4/iq4-projection-32k.json) | 705 tokens/s | 760 tokens/s | 7.8% | 46.48 → 43.14 s | 34.56 → 34.57 tokens/s |

Each result is a median of three measurements following a full warmup. Both builds used the same server executable, verified model shards, input token IDs, CPU-mapped per-layer embeddings, Flash Attention, 4,096-token batch and 2,048-token microbatch. Each request processed the full input with no cache reuse or speculation and generated 192 greedy tokens. Startup and tokenization are excluded. The code prompt is an excerpt of b13044's `ggml/src/ggml.c`.

The 16K control ran first and measured 719.4, 710.9 and 713.3 tokens/s. The new build measured 781.9, 785.9 and 789.4. At 32K we reversed the order. The new build measured 744.4, 759.8 and 763.9 tokens/s, followed by 703.9, 705.6 and 705.1 for the control. These fresh controls differ slightly from the earlier 718 and 700 tokens/s. Total request times fell from 28.28 to 26.16 seconds at 16K and from 52.05 to 48.66 seconds at 32K.

All 16 requests, including warmups, matched the previous reference token IDs and output text exactly for each prompt. Generation speed changed by less than 0.6%. These tests cover two inputs, one model and one Mac. They do not establish identical results on other checkpoints, devices or compiler versions.

## What changed

A separate 16K trace of the [MoE build](QWEN4_MOE.md) pointed to a 2,048-input, 12,288-output Q5_K matrix as the largest dense projection cost. It accounted for about 624 ms across two sampled graphs. Flash attention took about 483 ms in the first sample and 804 ms in the second. These measurements guided the choice of operators. They are excluded from the paired timings.

- **Dense projections.** The [weight loader](../validation/gguf/projection.metal) unpacks four Q5_K codes per word and prepares the next tile before waiting for the previous multiply to release shared memory. The Q8_0 path uses the same scheduling with its existing unpacker. Both keep the original FP32 activation input, accumulation order and bounded output store. The last partial output tile repeats the last valid weight row for inactive lanes. The store discards those columns.
- **Sparse attention.** Eight query heads read the same keys and values together. Each SIMD group counts the valid keys in a block once. This works because b13044's index builder places all padding at the end. The [merge](../validation/gguf/sparse_merge.metal) keeps one side of each reduction in registers, preserving the original reduction tree. Four SIMD groups handling eight heads need 16,512 bytes of shared memory, the same as the previous four-head path.
- **Dispatch.** The [builder](../validation/gguf/build_prefill_v4.py) checks source hashes and preserves the earlier eligibility checks. The new attention path needs at least 256 queries, a sparse capacity of at least 1,024 keys, 256-wide FP16 keys and values, a shared mask and a multiple of eight query heads per KV head. Other layouts retain the previous path. The new dense path requires FP32 activations with Q5_K or Q8_0 weights on the tensor backend. Neither optimization checks the name of the model.

Staging the activations at lower precision changed the tensor digests and increased latency. We excluded it. Larger matrix tiles, alternating shared buffers, and changes to Q6_K failed to give consistent gains. A four-head attention variant improved a synthetic workload but saved much less time on the full 16K prompt than the eight-head variant.

## Operator checks

All **190,477,243 FP32 values** across 49 [operation tests](../evidence/qwen4/iq4-projection-tensors.json) matched. The 16 attention cases use direct byte comparisons. The remaining 33 use SHA-256 over every output byte. The probes reject nonfinite outputs. Tests include partially filled key blocks, multiple streams, interleaved layouts, padded expert indices, nonuniform routing, partial output tiles and a single Q5_K block.

| Synthetic operation | Previous | New | Time saved |
|---|---:|---:|---:|
| Sparse attention, 1,024 queries, 16,384 keys, capacity 2,051 | 33.235 ms | 23.772 ms | 28.5% |
| Interleaved attention, 2,048 queries, 12,288 keys, capacity 2,048 | 48.179 ms | 43.270 ms | 10.2% |
| Two streams, 257 queries, 2,048 keys, capacity 1,025 | 10.143 ms | 9.638 ms | 5.0% |
| Q5_K, 2,048 inputs → 12,288 outputs | 10.207 ms | 9.436 ms | 7.6% |
| Q8_0, 4,096 inputs → 2,048 outputs | 3.384 ms | 3.261 ms | 3.6% |
| Q8_0, 8,192 inputs → 260 outputs | 1.190 ms | 1.067 ms | 10.3% |

The dense rows use 2,048 tokens. Attention timings use seven calls after one warmup, and dense timings use eleven calls after two warmups. Some small operations took longer, including 133-query attention (1.420 → 1.900 ms) and Q6_K at 2,048 tokens (1.017 → 1.052 ms). Both retain their earlier code paths. Individual sub-millisecond changes should be interpreted cautiously.

## Distance to 1,000 tokens/s

The 32K request would need roughly **24% less prompt time** to hit 1,000 tokens/s. A separate diagnostic run sampled four 2,048-token graphs. The table compares the [archived MoE profile](../evidence/qwen4/iq4-moe-32k.json) with the [new profile](../evidence/qwen4/iq4-projection-32k.json). Instrumentation changes command scheduling, so these samples indicate where time goes and cannot precisely attribute the paired speedup.

| GPU work, four graphs combined | Earlier trace | New trace | Share of new trace |
|---|---:|---:|---:|
| Dense projections | 3,138 ms | 3,048 ms | 28.5% |
| Expert projections | 2,166 ms | 2,192 ms | 20.5% |
| Flash attention | 2,542 ms | 1,868 ms | 17.4% |
| Gated DeltaNet | 760 ms | 759 ms | 7.1% |
| All sampled work | 11,446 ms | 10,711 ms | 100% |

Attention time fell by **26.5%** across these graphs. On graph 16 it fell from 799 to 504 ms. Even removing the new attention cost entirely would fall short of the target if these shares held for the whole request. A useful next experiment is to profile the 21.4% grouped as `other` and test which intermediate copies, normalizations and elementwise operations can be fused around the projections without changing rounding.

## Reproduce

Use the [verified UD-IQ4_XS shards](QWEN4_BENCHMARK.md#running-the-4k-and-16k-test), CMake, Ninja, and Xcode with Metal support. Set `source_dir` to a clean [llama.cpp b13044 checkout](https://github.com/ggml-org/llama.cpp/tree/b13044), `release` to the extracted macOS ARM64 release, and `model` to the first shard. From the repository root, choose an unused output directory.

```sh
set -e
dir=.cache/qwen4-projection
python3 -B -m validation.gguf.build_prefill_v4 --source "$source_dir" --release "$release" --out "$dir"
python3 -B -m validation.gguf.check_prefill --projection "$dir" "$dir/tensors.json"
for mode in moe projection; do
  python3 -B -m validation.gguf.orders --server "$dir/$mode/llama-server" --model "$model" \
    --cpu-ple --profile b4096+ub2048 --context 18432 --lengths 16384 --tokens 192 \
    --repeats 3 --out "$dir/orders-$mode.json"
done
python3 -B -m validation.gguf.prefill_trials --moe "$dir/orders-moe.json" \
  --projection "$dir/orders-projection.json" --output "$dir/orders-report.json"

for mode in projection moe diagnostic; do
  repeats=3
  if [ "$mode" = diagnostic ]; then repeats=1; fi
  python3 -B -m validation.gguf.orders --server "$dir/$mode/llama-server" --model "$model" \
    --cpu-ple --profile b4096+ub2048 --context 34816 --lengths 32768 \
    --source-file "$source_dir/ggml/src/ggml.c" --tokens 192 --repeats "$repeats" \
    --out "$dir/code-$mode.json"
done
python3 -B -m validation.gguf.prefill_trials --moe "$dir/code-moe.json" \
  --projection "$dir/code-projection.json" --profile-log "$dir/code-diagnostic.log" \
  --output "$dir/code-report.json"
```
