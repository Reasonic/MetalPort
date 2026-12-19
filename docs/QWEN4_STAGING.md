# Where Qwen4 spends its prefill time

On a 10-core M5 MacBook Pro with 32 GB of unified memory, Qwen4-35B-A3B UD-IQ4_XS reached **898 tokens/s at 16K** and **871 tokens/s at 32K**. The largest hidden cost was the paired expert projection. Preparing its inputs once saved 6.5–7.9% of that operation's time. All 32 fresh benchmark responses matched the archived 192 greedy token IDs and text hashes. The 1,200 tokens/s target is still open.

## Full prompts

| Prompt | Packed control | Staged build | Observed change | Time to first token | Generation |
|---|---:|---:|---:|---:|---:|
| 16,384 order-analysis tokens | 798.4 tokens/s | 898.0 tokens/s | +12.5% | 20.55 → 18.25 s | 31.93 → 33.59 tokens/s |
| 32,768 code tokens | 848.1 tokens/s | 871.1 tokens/s | +2.7% | 38.65 → 37.64 s | 33.75 → 33.27 tokens/s |

Each value is the median of six measurements per build and prompt, combining both orders. Each server processed a full warmup followed by three measured requests. This test uses b13044, 4,096-token batches, 2,048-token microbatches, zero cached tokens and no speculation. The 32K input comes from the pinned `ggml/src/ggml.c`. Startup and tokenization are excluded.

| Run order | Control samples in tokens/s | Staged samples in tokens/s |
|---|---|---|
| [16K, control first](../evidence/qwen4/iq4-staged-16k.json) | 752.3, 781.2, 800.1 | 851.1, 902.9, 915.5 |
| [32K, staged first](../evidence/qwen4/iq4-staged-32k.json) | 850.8, 839.4, 851.2 | 865.3, 834.4, 853.5 |
| [16K, staged first](../evidence/qwen4/iq4-staged-16k-reverse.json) | 796.6, 817.6, 891.4 | 893.1, 887.2, 916.2 |
| [32K, control first](../evidence/qwen4/iq4-staged-32k-reverse.json) | 829.0, 845.4, 855.5 | 876.9, 883.3, 880.3 |

**How much of the difference is repeatable?** Both orders favored the staged build, but the 16K control was unusually slow and available disk space changed substantially during the first comparison. At 32K the difference varied from 0.3% to 4.1% by order. Generation at 32K slowed by about 1.4%. Relative to the [archived packed medians](QWEN4_SPARSE.md) of 894.3 and 867.8 tokens/s, the new medians are only about 0.4% higher at either length. The isolated tests give better evidence of kernel improvements than the full-model numbers give for a particular speedup.

## Distance to 1,200 tokens/s

The median prompt time would have to fall by another **4.59 seconds at 16K** (25.2%) and **10.31 seconds at 32K** (27.4%). For scale, removing every millisecond of the expert pair would recover only about 14% of the diagnostic sample. Using the measured operator savings and rough trace shares suggests a gain closer to 1–2% of total time from these two changes. That estimate assumes the diagnostic proportions hold during normal inference. Further work needs to include dense matrix multiplies and attention, which together took about 48% of the [earlier profile](QWEN4_SPARSE.md).

## What the profiler missed

The [earlier profile](QWEN4_SPARSE.md) put **29.9%** of sampled GPU time in `other`. It classified a whole command buffer by the first operation. That placed matrix multiplies following the expert router in the same category as routing. Counting only buffers labelled `MUL_MAT_ID` missed the most expensive part of the routed expert computation.

The [new trace](../evidence/qwen4/iq4-trace-32k.json) preserves those original categories and splits the unlabelled buffers at structural fusion boundaries. It records the operations actually encoded and the first operation's output dimensions and input layouts. A tilde joins fused nodes. A plus separates multiple encodes in a buffer. A single amount of GPU time belongs to the entire buffer.

The new sample attributed 3,293.4 of 10,640.5 ms to the old catch-all category, **31.0%**. The table groups its entries across shapes. These are measurements from a fresh run. The historical 29.9% had no detailed labels to recover.

| Work inside the old category | GPU ms | Share of category | Share of sample |
|---|---:|---:|---:|
| Routed gate and up projections with SwiGLU | 1,465.3 | 44.5% | 13.77% |
| Four-stream residual update, RMS normalization and scaling | 600.4 | 18.2% | 5.64% |
| Concatenation | 248.2 | 7.5% | 2.33% |
| Weighted sum over expert outputs | 222.2 | 6.7% | 2.09% |
| Other standalone multiplies | 201.7 | 6.1% | 1.90% |
| Sigmoid | 115.0 | 3.5% | 1.08% |
| Contiguous copies | 104.1 | 3.2% | 0.98% |
| Standalone additions | 89.1 | 2.7% | 0.84% |
| Im2col | 63.2 | 1.9% | 0.59% |
| RMS normalization with scaling | 54.5 | 1.7% | 0.51% |

The [reader](../validation/gguf/trace_report.py) checked every node interval in 8,636 timed buffers covering four graphs of 5,386 nodes each. Empty buffers accounted for 0.51 ms inside the old category. The diagnostic records summed command-buffer durations. Splitting work changes scheduling, and these percentages are approximate guides to optimization.

We also logged the encodes in the four preceding graphs (3, 7, 11 and 15) with normal command boundaries. Each had 39 paired expert projections and 77 fused four-stream updates. Three of those graphs used the existing fused convolution 29 times each. Splitting the graph separated that convolution from its inputs and inflated the cost of concatenation. We excluded that apparent opportunity from the savings estimate.

## What changed

The [experimental builder](../validation/gguf/build_stage_v10.py) modifies only the b13044 llama.cpp Metal backend. It uses shapes, layouts and graph relationships to select the kernels. This experiment is separate from automatic PyTorch compatibility in MetalPort.

* **Routed expert projections.** The previous IQ4_XS kernel read the same FP32 activations and converted them to half precision for every output tile. The new kernel converts them once alongside the route map and reads the result after the existing barrier. For a 2,048 × 2,048 input this stage uses 8 MiB of otherwise unused gate storage. The path requires a contiguous shared input, sufficient aligned scratch space and no overlaps. The matrix inputs retain the same half values, and the accumulators remain FP32. Q4_K keeps its previous path.
* **Sigmoid gates.** A [single kernel](../validation/gguf/sigmoid_product.metal) reads a dense or row-padded gate projection and multiplies the sigmoid by the activation. A gate with 8,388,608 values avoids a 32 MiB write and subsequent 32 MiB read. An independent intervening sigmoid still produces its own output. If the intermediate is visible, has another consumer, or the layout is unsafe, the original operations run.

Changing expert tile traversal slowed the isolated operation. Enabling the gate fusion during graph planning caused repeated graph reallocations in the first full-model experiment. The retained implementation only fuses within an existing command buffer after allocation. Profiling and rejected builds are excluded from the throughput results.

## Operator results

The [timing harness](../validation/gguf/time_fusion.py) alternated build order over four rounds. Each cell is the median of four round medians, with 16 warmups and 65 synchronized measurements per round. Each timed output was checked against both reference digests. These timings include the activation conversion and any independent side operation.

| Operation | Packed control | Staged build | Time saved |
|---|---:|---:|---:|
| [IQ4_XS pair](../evidence/qwen4/iq4-staged-expert-times.json), skewed routing | 8.584 ms | 8.030 ms | 6.5% |
| IQ4_XS pair, uniform routing | 7.884 ms | 7.262 ms | 7.9% |
| [Strided gate](../evidence/qwen4/iq4-staged-product-times.json) with an independent sigmoid | 1.545 ms | 1.047 ms | 32.2% |
| Contiguous gate | 1.557 ms | 1.032 ms | 33.7% |
| Gate with 1,536 features and 129 tokens | 0.218 ms | 0.210 ms | 3.5% |

The first two cases use 2,048 tokens, 2,048 input features, 512 output features and eight assignments across 256 experts. The two large gates use 4,096 features and 2,048 tokens. Per-shape timings for the fallbacks vary in both directions.

The separate 32K diagnostic observed 1,248 staged expert dispatches and 992 fused gate dispatches across the warmup and repeat. The expert dispatches cover all 39 paired projections per microbatch. There were 30 three-node gate matches and one two-node match per microbatch. Both full responses matched the archived input, token and text hashes. The diagnostic run is excluded from the timing comparison.

## Correctness

The [tensor comparison](../evidence/qwen4/iq4-staged-tensors.json) matched all 152 outputs byte for byte or by SHA-256 of the complete tensor. The 24 attention results and 128 other outputs total 467,942,306 FP32 values per build. The [expert probe](../validation/gguf/pair_probe.cpp) includes an exact fit for the temporary storage, insufficient space, unused routes, uneven widths and an exposed gate. The [gate probe](../validation/gguf/product_probe.cpp) checks the intervening sigmoid's output, an exposed intermediate, repeated operands, a misaligned gate and tail shapes. Separate diagnostic counts confirm dispatches and fallbacks.

The end-to-end check uses the same model shards, tokenizer, CPU placement for per-layer embeddings, context, Flash Attention and generation settings on both sides. Every request processes the whole prompt from scratch. Greedy token IDs and text hashes can detect a changed answer on these prompts. They cannot establish equivalence on every input or model.

## Reproduce

Use the [pinned UD-IQ4_XS weights](QWEN4_BENCHMARK.md#running-the-4k-and-16k-test), [llama.cpp b13044](https://github.com/ggml-org/llama.cpp/tree/b13044) sources and the matching macOS ARM64 release. Set `source_dir`, `release` and `model` to those locations. The model path points to the first shard. The builds need Xcode with Metal support, CMake, Ninja and a fresh output directory. Run from the repository root.

```sh
set -e
dir=.cache/qwen4-staging
python3 -B -m validation.gguf.trace_prefill --source "$source_dir" --release "$release" --out "$dir/audit"
python3 -B -m validation.gguf.build_stage_v10 --source "$source_dir" --release "$release" --out "$dir/build"
python3 -B -m validation.gguf.check_prefill --staged "$dir/build" "$dir/tensors.json"
for suite in staged product; do
  python3 -B -m validation.gguf.time_fusion --"$suite" "$dir/build" "$dir/tensors.json" "$dir/$suite-times.json"
done

run_prompt() {
  label=$1
  backend=$2
  repeats=$3
  n=$4
  shift 4
  python3 -B -m validation.gguf.orders --server "$dir/$backend/llama-server" --model "$model" \
    --cpu-ple --profile b4096+ub2048 --tokens 192 --repeats "$repeats" \
    --context "$((n+2048))" --lengths "$n" --out "$dir/$label.json" "$@"
}
code="$source_dir/ggml/src/ggml.c"
run_prompt audit32 audit/trace 1 32768 --source-file "$code"
python3 -B -m validation.gguf.trace_report "$dir/audit32.json" evidence/qwen4/iq4-packed-32k.json "$dir/trace.json"
run_prompt fixed32 build/diagnostic 1 32768 --source-file "$code"

for mode in packed staged; do
  run_prompt "${mode}16" "build/$mode" 3 16384
done
for mode in staged packed; do
  run_prompt "${mode}32" "build/$mode" 3 32768 --source-file "$code"
done
for mode in staged packed; do
  run_prompt "${mode}16r" "build/$mode" 3 16384
done

for mode in packed staged; do
  run_prompt "${mode}32r" "build/$mode" 3 32768 --source-file "$code"
done

for tag in 16 32 16r 32r; do
  set --
  if [ "$tag" = 32 ]; then set -- --profile-log "$dir/fixed32.log"; fi
  python3 -B -m validation.gguf.prefill_trials --packed "$dir/packed$tag.json" \
    --staged "$dir/staged$tag.json" --output "$dir/report$tag.json" "$@"
done
```

The trace and the staged diagnostic use different command boundaries and should never be used to estimate a speedup against one another. The trace expects graphs 3, 7, 11 and 15 under normal scheduling and 4, 8, 12 and 16 with timers. For a different checkpoint or graph layout, omit the diagnostics and the `--profile-log` option.
