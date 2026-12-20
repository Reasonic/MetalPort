# Decoder projections and strided cache replay

On an Apple M5, the optional packed projection path matched native MPS on **24,576 generated tokens** across Qwen2.5, Qwen3 and Gemma 3. We compared all 4,636,803,072 FP32 logit values bit for bit. The tests use macOS 26.6.2, PyTorch 2.9.1 with Transformers 4.57.3 and PyTorch 2.14.0 with Transformers 5.25.1. Each reference uses the same model, software, FP32 weights and SDPA settings as its candidate.

## What changed

- PyTorch 2.14.0 on Apple M5 can opt into packed projections. The cache verifies each weight and its first reduction before reusing a packed copy. The runtime keeps the native path when those checks fail.
- U11 journal replay supports writes through `as_strided` views of an entire mutable state input. It checks the actual sizes, strides and storage offset before constructing the view. Each dimension must fit inside the declared tensor and the addresses must be provably disjoint. Padded and interleaved layouts work. Nested raw storage views, negative strides and overlapping layouts remain outside this path.
- The two changes are independent. Decoding used eager SDPA. The separate journal experiment used generated key/value data and a CPU reference. These are correctness results, with no inference about speed.

## Counts

| Check | Per build | Both builds |
| --- | ---: | ---: |
| Eligible projection configurations | 3,616 | 7,232 |
| Warm packed calls identical to native MPS | 231,392 | 462,784 |
| Other warm calls identical to native MPS | 32 | 64 |
| Full generations, 512 tokens each | 24 | 48 |
| Successful strided cache updates | 196,608 | 393,216 |
| Late failures with exact rollback | 196,608 | 393,216 |

The projection sweep used all eligible two-dimensional BF16 tensors in the three pinned checkpoints, expanded to FP32 without rounding. We tested batches of 1, 2, 4 and 8, plain and biased projections where eligible, and 64 fresh inputs after each cold call. The generation test used eight prompts per checkpoint with fresh KV state and a persistent projection cache. It exercised 3,735,558 packed calls across both builds. Equality is checked against the matching build, without requiring two different PyTorch versions to produce the same answer.

The strided replay test varied sequence lengths from one to capacity, head counts, channel widths and padding. It used four layouts and FP32, FP16 and BF16. Every replay wrote both planes and revisited alternate channels. A deliberately invalid read after those writes had to restore the entire allocation including guard values. Successful outputs could not alias mutable input storage. This does not establish arbitrary CUDA graph capture, concurrent rollback, or replay of raw device commands.

## Reproduce

Use the project compiler environment and install the matching Transformers version. Run once per build in separate output directories. The checkpoint downloader uses the repository's [file lock](../../ports.lock.json).

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
python fetch_ports.py qwen qwen3 gemma
mkdir -p results
for name in qwen qwen3 gemma
do
  python -m benchmarks.field.projection_replay "$name" "results/$name.json" --seed 19986001 --count 64
  python -m benchmarks.field.packed_generation "$name" "results/decoded-$name.json" --prompts 8 --tokens 512
done
python -m benchmarks.field.strided_state results/strided.json --sets 32 --repeat 512
python -m benchmarks.field.verify_cache_layouts
```

The last command audits the [saved reports](../../evidence/field/cache-layouts) offline. It checks pinned weights, the prompt and layout inventory, counts and shared runtime fingerprints within each experiment. The numerical assertions run during generation and replay. No weights or raw logits are included.
