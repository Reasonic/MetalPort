# Decoder speed and compatibility on M5

[Full model timings](../../PERFORMANCE.md#faster-decoding-on-m5) · [Use the optimizations](../../GUIDE.md#pack-weights-for-repeated-generation) · [Open items](../../CHECKLIST.md)

## Optimization log

The first five experiments use the [v0.30 grouped attention shader](intervals.py) as the control. Each tests five FP32 geometries with an identical query and KV prefix. Two warmups precede six alternating pairs. Each timing covers 24 calls, or 32 for the [unroll sweep](factors.py), with synchronization at both ends. Every candidate must reproduce the control bits. Ratios above one favor the candidate.

| Round | Change | Decision |
| ---: | --- | --- |
| 1 | Synchronize multiple query heads together | [1.004× median](../../evidence/round132/intervals.json). Extra scratch space brought little benefit alone. |
| 2 | Unroll key loads four times | 0.991× median and 0.841× on one shape. Keep the existing key loop. |
| 3 | Compile constant key and value strides | 0.997× median. Keep strided caches. |
| 4 | Unroll value accumulation four times | 1.061× median. All five shapes improved without changing accumulation order. |
| 5 | Combine scheduling, unrolling and stride changes | 1.062× median for all changes together. The extra specializations gave little median improvement over unrolling alone. |
| 6 | [Compare unroll factors 2, 4, 8, 16 and 32](../../evidence/round132/factors.json) | Use eight for unmasked FP32 tiles without fused append. It gave 1.087× at the median and the strongest result on the 14-head shape. Thirty-two had a slightly higher overall median at 1.096×. |
| 7 | Fuse both half rotations, sine and cosine products and sums | [Qwen2.5](../../evidence/round132/variants-qwen.json) took 66.19 ms with the complete route and 71.45 ms without this step. Keep separate multiply and add rounding. |
| 8 | Fuse RMS normalization after variance reduction | [Qwen3](../../evidence/round132/variants-qwen3.json) took 105.55 ms with the complete route and 112.55 ms without this step. Keep PyTorch’s reduction and compute the reciprocal after rounding the square root. |
| 9 | Cache smaller biased projections | Lower the threshold for eligible biased matrices to 65,536 weights. Qwen2.5 took 70.42 ms without these smaller entries. The extra cache grew by about 8 MiB overall. Bias-free projections retain the old threshold. |
| 10 | Shift the four-bit exponent range | Compare bases 108–111. Use 109. Although 108 was faster on some shapes, it forced 32 wider copies on Qwen3 and 67 on [Gemma](../../evidence/round132/variants-gemma.json). Base 109 needed zero and two respectively. |
| 11 | Reserve space for multi-token updates | [Twelve cases](../../evidence/round132/chunks.json) matched ordinary Transformers cache contents. The median speed ratio was 12.52× for the append loop alone. |

The [component study](ablation.py) times five warm runs following one preparation run per variant. Each row removes one change or moves the exponent range while keeping the rest of the optimized path. These measurements use a fixed order and can be noisy. Several changes had little impact individually on [TinyLlama](../../evidence/round132/variants-llama.json). Use the [balanced study](compare.py) for comparisons between releases.

## Quality and limits

The timed unit is eight greedy predictions using the same pretrained FP32 model weights, token and starting KV cache. Each ordering of native MPS, v0.30 and v0.31 runs once after warmup. The v0.30 control loads the old weight cache, attention shaders and KV reservation logic with hash checks and disables the new decoder wrappers. Fresh runs include packing, validation and KV growth. Warm runs retain the weight cache but still start from a separate copy of the original KV prefix. Neither includes model loading, prefill, copying the prompt cache or initial shader compilation.

The [model harness](../round130/compare.py) checks finite logits, the same greedy choices as native MPS and relative L2 error below 0.0001. It also checks previously recorded logits hashes on every run and KV hashes on the first and last trials. The [second prompt](../round129/decode.py) checks 64 greedy tokens, logits and KV contents with packing enabled and disabled. The [CLI check](../../evidence/round132/generate.json) compares a 32-token Transformers generation with the two settings.

The optional decoder kernels use PyTorch 2.9.1 on the base M5 with Transformers 4.57.x. The compiler checks function bytecode, constants, names and calling conventions for the two supported operations. It restores the original functions at session exit. Inputs must be contiguous FP32 tensors in an eligible inference session. Custom operations and unsupported shapes keep their original code. [Numerical tests](../../tests/test_decode_fusion.py) cover 90 normalization configurations, unequal query and KV head counts, independent sine and cosine halves, fallback and cleanup.

## Compatibility checks

The [same tests](coverage.py) ran against the [v0.30 wheel](../../evidence/round132/before.json) and the [v0.31 wheel](../../evidence/round132/after.json). These are additional regression cases outside the 400-case compatibility benchmark.

| Item | Previously missing behavior | Current scope |
| --- | --- | --- |
| U01 | Device math declarations and LLVM lowering | Five FP32 functions, including halfway cases for rounding |
| U02 | Masked Triton vectors using math namespace calls | Fused floor, ceiling and base-two exponent with output guards |
| U03 | Inline extension build choices | Three numeric macro configurations with verified launch code |
| U04 | Conditional CuPy RawModule source | Three option values and a partial final block |
| U07 | Storage reuse across multi-token writes | Strided chunks, alias handling, capacity boundaries and three dtypes |

For U07 the prior implementation could already produce correct tensors by concatenation. It failed the storage reuse requirement. [Cache timings](chunks.py) cover 16 appends after 1,024 tokens with two sequences, four KV heads, width 64, and chunks of 2, 3, 4 or 8. Both paths start with a fresh layer each round. The comparison includes the first reservation. End-to-end decoding speedups are much smaller.

## Release checks

The source and installed wheel each passed 638 regression tests and [400 compiler checks](../../evidence/round132/compatibility.json) using seed 132030. The [community benchmark](../../evidence/round132/m5.md) produced the v0.30 FastWan video hash. One FP16 single-query attention timing at 4,096 cached tokens varied considerably. The combined run measured 0.514 ms, the [wheel](../../evidence/round132/wheel.json) measured 0.258 ms, and the repeats measured [0.256 ms](../../evidence/round132/repeat-1.json) and [0.257 ms](../../evidence/round132/repeat-2.json). The combined run stays in the reference table. The decoder results above use a separate FP32 test.

## Reproduce

Use the [pinned environment and four checkpoints](../round129/README.md) and a trusted checkout with the v0.30 tag. The two wheel checks need the corresponding installed packages in separate environments. Keep assertions on and use fresh output paths.

```sh
set -e
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
mkdir -p outputs/decoder/v030/compiler
for file in linear_cache.py linear_cache.metal infer_paged.py infer_paged.metal query_tile.metal compiler/kv_reserve.py
do
  git show "v0.30:metalport/$file" > "outputs/decoder/v030/$file"
done
for test in intervals factors chunks coverage
do
  python "validation/round132/$test.py" "outputs/decoder/$test.json"
done
for model in qwen qwen3 llama gemma
do
  python validation/round132/compare.py "$model" outputs/decoder/v030 "outputs/decoder/$model.json"
  python validation/round132/ablation.py "$model" outputs/decoder/v030 "outputs/decoder/variants-$model.json"
done
```

To run `coverage.py` against the installed version instead of the checkout, put its package directory first on `PYTHONPATH` and use `python -P`. Check the recorded version and runtime hash before comparing results.
