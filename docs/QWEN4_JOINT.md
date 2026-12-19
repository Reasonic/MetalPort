# Q5 matrix multiplication and sparse attention on the M5

**Keep the existing defaults.** Qwen4-35B-A3B UD-IQ4_XS processed 32K code tokens 1.3% faster with the experimental build and 16K order-analysis tokens 1.6% slower. Neither prompt reached 1,200 tokens/s. The results are too close to the [previous run-to-run variation](QWEN4_LOCALITY.md) to claim an overall win.

## Matched runs

| Prompt | Staged tokens/s | Joint tokens/s | First token | Decode tokens/s |
|---|---:|---:|---:|---:|
| [16,384 tokens](../evidence/qwen4/iq4-joint-16k.json) | 902.2 | 888.1 | 18.16 → 18.45 s | 34.89 → 34.76 |
| [32,768 tokens](../evidence/qwen4/iq4-joint-32k.json) | 875.1 | 886.8 | 37.46 → 36.97 s | 33.28 → 34.38 |

These medians use three fresh requests after a full warmup for each build and length on a 10-core M5 MacBook Pro with 32 GB. The joint build ran first at 16K and second at 32K. We used one order per length. The control was a fresh [staged build](QWEN4_STAGING.md). Both used llama.cpp b13044 with identical weights, per-layer embeddings on CPU, 4,096-token batches, 2,048-token microbatches, no speculation and zero reused prompt tokens. Prompt throughput excludes model loading, tokenization and generation. Every one of the 16 responses matched the archived 192 greedy token IDs and text by SHA-256. This experiment changes a separate GGUF backend. It does not change how standard PyTorch applications run.

## Design and limits

The largest Q5 projection in [the trace](../evidence/qwen4/iq4-trace-32k.json) produces QKV and gate rows for linear attention. Sparse attention uses separate layers. A direct fusion would skip the recurrent path. Instead, the [builder](../validation/gguf/build_joint_v12.py) combines changes to how both kinds of layers share data.

* **Q5_K.** Eight SIMD groups share a 128-column by 128-token output tile. Each pair of lanes unpacks 64 weights per row in the original order. The kernel uses 16 KiB of shared memory and accumulates in FP32. It requires FP32 inputs on the tensor path, at least 1,024 input features and full 128-wide tiles with at least 512 tokens and 512 output features. Smaller and partial tiles retain the control path.
* **Sparse attention.** A SIMD exclusive sum replaces five shuffle steps for the per-lane position in a row. The prefix across SIMD groups, mask capacity, bias bits, overflow rescan and reduction order stay intact. The candidate includes the previous [Q8 loader and 16-query scheduling](QWEN4_LOCALITY.md), so the full model comparison cannot isolate any single change.

We screened five variants that expanded Q5 weights into temporary storage, then fourteen combinations of tile shapes, group counts and attention schedules. Expansion took 22–24 ms on the largest matrix compared with about 8 ms for in-kernel unpacking. Temporary storage was dropped. The final timings below use four alternating rounds. Each entry is the median of round medians.

| Operation | Staged | Joint |
|---|---:|---:|
| [Q5, 2,048 → 12,288](../evidence/qwen4/iq4-joint-dense-times.json) | 8.517 ms | 8.584 ms |
| Q5, 2,048 → 4,096 | 1.560 ms | 1.599 ms |
| Q8, 2,048 → 8,192 | 6.040 ms | 5.853 ms |
| [Scattered keys, 2,048 × 12,288](../evidence/qwen4/iq4-joint-attention-times.json) | 44.640 ms | 42.101 ms |
| [Shared blocks, 2,048 × 16,384](../evidence/qwen4/iq4-joint-blocks-times.json) | 45.171 ms | 46.716 ms |

The [tensor suite](../evidence/qwen4/iq4-joint-tensors.json) matched 24 attention outputs and 128 other tensors. The three shared-block cases matched across all timing rounds. This verifies the tested inputs only.

**What would it take to reach 1,200?** At 32K, the joint build would need to cut prompt time by another 26.1%, about 9.6 seconds. The previous trace assigned 10.7% of sampled time to the largest Q5 projection and 17.7% to all flash attention. Even halving both costs would save only about 14% if those shares carry over. The earlier estimate of a 2.4× requirement covered all dense projections plus attention, including Q8 and gated projections. The measurements favor profiling recurrent attention and expert execution alongside these kernels.

## Reproduce

Use the [pinned weights and tools](QWEN4_BENCHMARK.md#running-the-4k-and-16k-test) and [build prerequisites](QWEN4_STAGING.md). Set `model` to the first shard, `source_dir` to pristine b13044 source and `release` to the extracted macOS ARM64 release. Run from the repository root with a fresh output directory.

```sh
set -e
dir=.cache/qwen4-joint
python3 -B -m validation.gguf.build_joint_v12 --source "$source_dir" --release "$release" --out "$dir/build"
python3 -B -m validation.gguf.check_prefill --joint "$dir/build" "$dir/tensors.json"
for suite in dense attention blocks; do
  python3 -B -m validation.gguf.time_fusion --joint "$suite" "$dir/build" "$dir/tensors.json" "$dir/$suite-times.json"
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
for mode in joint staged; do
  run_prompt "$mode" 16384 16
done
for mode in staged joint; do
  run_prompt "$mode" 32768 32 --source-file "$code"
done
for tag in 16 32; do
  python3 -B -m validation.gguf.prefill_trials --staged "$dir/staged$tag.json" \
    --joint "$dir/joint$tag.json" --output "$dir/report$tag.json"
done
```
