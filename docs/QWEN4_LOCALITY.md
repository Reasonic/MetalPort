# Qwen4 long prompts on M5 · Dense projections and sparse attention

**Keep this build opt-in.** The candidate reached **876 prompt tokens/s at 16K** and **866 at 32K**. The faster build changed with run order at each length. We did not establish a repeatable end-to-end speedup or reach 1,200 tokens/s.

This experiment uses Qwen4-35B-A3B UD-IQ4_XS on a MacBook Pro with a 10-core M5 and 32 GB of unified memory. It changes the Metal backend of llama.cpp b13044. The default MetalPort runtime and stock llama.cpp are unchanged.

## Full prompts

| Input tokens | Staged tokens/s | Candidate tokens/s | Change | First token | Decode tokens/s |
|---|---:|---:|---:|---:|---:|
| 16,384 order-analysis | 879.8 | 875.8 | -0.5% | 18.63 → 18.72 s | 33.75 → 32.03 |
| 32,768 code | 852.5 | 865.5 | +1.5% | 38.46 → 37.87 s | 32.71 → 33.24 |

The control is the [staged backend](QWEN4_STAGING.md) rebuilt alongside the candidate. Both used the same server, model shards, CPU placement for per-layer embeddings, 4,096-token batches and 2,048-token microbatches. Each request processed the entire prompt with no cached tokens or speculation and generated 192 greedy tokens. The rates use server-reported time for the complete prompt. Startup, tokenization and decoding are excluded. First-token time is measured separately by the client.

Each number is the median of six measured requests per build and length, pooled across both orders. Each fresh server ran one full warmup and three measured requests. All 32 responses, warmups included, matched the archived prompt, generated token IDs and text by SHA-256. The code prompt is drawn from the pinned `ggml/src/ggml.c`.

| Raw measurements | Staged first | Candidate first |
|---|---|---|
| 16K | [First pair](../evidence/qwen4/iq4-locality-16k.json) | [Reverse](../evidence/qwen4/iq4-locality-16k-reverse.json) |
| 32K | [Reverse](../evidence/qwen4/iq4-locality-32k-reverse.json) | [First pair](../evidence/qwen4/iq4-locality-32k.json) |

At 16K the candidate lost 0.6% in the first comparison and gained 0.8% in reverse. At 32K it lost 2.0% and gained 3.0%, respectively. Its individual 32K measurements ranged from 812 to 879 tokens/s. Generation also varied, with a lower pooled decode rate at 16K. The previous [staging report](QWEN4_STAGING.md) used a different session and recorded higher absolute prompt rates than this one.

Reaching **1,200 tokens/s** would require cutting the candidate’s prompt processing time by about **27% at 16K** and **28% at 32K**. At 32K that means recovering about 10.6 seconds per request. The earlier [GPU trace](../evidence/qwen4/iq4-trace-32k.json) attributed about 47% of sampled time to dense projections and attention. If that profile holds and all other time stays fixed, those two categories combined would need to run about **2.4× faster** at 32K.

## What changed

* **Dense projections.** The [Q8_0 loader](../validation/gguf/build_locality_v11.py) reads four signed codes at a time through two 16-bit loads. A 34-byte block can begin on a two-byte boundary. The loop always processes 32 weights per row and retains the same half weight tiles, FP32 inputs and FP32 accumulation order. It runs on the tensor path with at least 512 output features, at least 256 tokens and a whole number of 32-element input blocks. Narrow projections and Q5_K retain their previous kernels.
* **Sparse attention.** For grouped sparse attention, the host dispatch and shader group 16 neighboring query positions at a time, up from eight. This changes which independent workgroups run near each other. The mask, selected keys, bias bits, head grouping, accumulation and cross-group merge are unchanged. The last group skips queries past the end.

The [complete tensor comparison](../evidence/qwen4/iq4-locality-tensors.json) passed 24 attention cases and 128 other outputs. The probes exercise short, odd, padded and batched inputs, multiple streams, finite mask biases, empty rows and the 65,535/65,536-key packing boundary. Three additional shared-block cases matched across all timing rounds. These checks establish equality on the tested inputs. They cannot establish accuracy on every model.

## Kernel measurements

Each entry is the median of four round medians with alternating build order. Dense cases used 16 warmups and 65 synchronized samples per round. Attention used four warmups and 15 samples. Negative changes mean lower latency.

| Operation | Staged | Candidate | Time change |
|---|---:|---:|---:|
| Q5, 2,048 → 12,288 (unchanged) | 8.139 ms | 8.139 ms | +0.0% |
| Q8, 4,096 → 2,048 | 3.014 ms | 2.957 ms | -1.9% |
| Q8, 2,048 → 512 | 0.620 ms | 0.595 ms | -4.1% |
| Q8, 8,192 → 260 (fallback) | 1.081 ms | 1.085 ms | +0.3% |
| Q8, 2,048 → 8,192 | 5.768 ms | 5.602 ms | -2.9% |
| Scattered, 1,024 queries × 16,384 keys | 22.752 ms | 22.591 ms | -0.7% |
| Scattered, 2,048 queries × 12,288 keys | 42.376 ms | 39.523 ms | -6.7% |
| Scattered, 257 queries × 2,048 keys, two streams | 9.310 ms | 9.343 ms | +0.4% |
| Scattered, 512 queries × 32,768 keys | 13.567 ms | 13.130 ms | -3.2% |
| Shared blocks, 1,025 queries × 8,192 keys | 21.690 ms | 22.023 ms | +1.5% |
| Shared blocks, 2,048 queries × 16,384 keys | 43.436 ms | 44.653 ms | +2.8% |
| Shared blocks, 512 queries × 32,768 keys | 11.451 ms | 11.723 ms | +2.4% |

See the [dense timings](../evidence/qwen4/iq4-locality-dense-times.json), [scattered-mask timings](../evidence/qwen4/iq4-locality-attention-times.json) and [shared-block timings](../evidence/qwen4/iq4-locality-blocks-times.json). The [mask probe](../validation/gguf/sparse_probe.cpp) scatters individual keys in the original suite. In the additional suite, 16 adjacent queries share four-key blocks, while row lengths vary and some entries have a negative bias. These are synthetic tests. Shapes and masks vary across the suites, so only compare builds within a row.

We rejected trial variants that changed tensor hashes, including some fixed-shape matrix operations. Wider gate tiles and alternate value loads also failed to improve the full set of screening cases. The tables above include only the two builds used for the prompt comparison.

The [earlier trace](QWEN4_STAGING.md) helps explain the gap. The largest Q5_K operation accounted for about 11% of sampled GPU time and remained essentially flat. Even if the best attention improvement held across all attention work (roughly 18% of the sample), it would save only about 1.2% of total sampled time. An isolated kernel gain cannot be applied to the entire prompt.

## Reproduce

Use the [pinned weights and tools](QWEN4_BENCHMARK.md#running-the-4k-and-16k-test) and [build prerequisites](QWEN4_STAGING.md). Set `model` to the first shard, `source_dir` to pristine b13044 source and `release` to the extracted macOS ARM64 release. Run from the repository root with a fresh output directory.

```sh
set -e
dir=.cache/qwen4-locality
python3 -B -m validation.gguf.build_locality_v11 --source "$source_dir" --release "$release" --out "$dir/build"
python3 -B -m validation.gguf.check_prefill --locality "$dir/build" "$dir/tensors.json"
for suite in dense attention blocks; do
  python3 -B -m validation.gguf.time_fusion --locality "$suite" "$dir/build" "$dir/tensors.json" "$dir/$suite-times.json"
done

run_prompt() {
  mode=$1
  n=$2
  tag=$3
  shift 3
  python3 -B -m validation.gguf.orders --server "$dir/build/$mode/llama-server" --model "$model" \
    --cpu-ple --profile b4096+ub2048 --tokens 192 --repeats 3 --lengths "$n" \
    --context "$((n+2048))" --out "$dir/$mode$tag.json" "$@"
}

code="$source_dir/ggml/src/ggml.c"
for mode in staged locality; do
  run_prompt "$mode" 16384 16
done
for mode in locality staged; do
  run_prompt "$mode" 32768 32 --source-file "$code"
done
for mode in locality staged; do
  run_prompt "$mode" 16384 16r
done
for mode in staged locality; do
  run_prompt "$mode" 32768 32r --source-file "$code"
done
for tag in 16 32 16r 32r; do
  python3 -B -m validation.gguf.prefill_trials --staged "$dir/staged$tag.json" \
    --locality "$dir/locality$tag.json" --output "$dir/report$tag.json"
done
```
