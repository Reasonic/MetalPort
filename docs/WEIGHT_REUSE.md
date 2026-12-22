# Weight reuse during verification

[Engine guide](NATIVE_ENGINE.md) · [Previous Q6 and Q8 experiments](VERIFICATION_SCHEDULES.md) · [Raw M5 measurements](../evidence/engine/weight-reuse.json)

**Keep the existing defaults.** Q5_K token pairs reduced isolated projection time by up to 16.6%. On Qwen2.5 the measured request savings were 0.8–1.6%. Both long Qwen4 requests finished later with the candidate. Expert sharing helped only with favorable routing. None of the new paths cleared the release criteria.

The [follow-up experiment](JOINT_EXPERTS.md) shares the routing plan and changes the private activation layout across both projections.

## Fresh model requests

The control used the earlier `q6-q8` verifier on a 10-core Apple M5 with 32 GB and llama.cpp b13044. The candidate added Q5_K token pairs. Both workers used the same executable and libraries except for the Metal library. These are greedy tests. The target always scores the full vocabulary. They provide no sampling or cross-device guarantee.

| Qwen4-35B-A3B UD-IQ4_XS | Prompt tokens/s | Decode tokens/s | Target verification | Worker time |
| --- | ---: | ---: | ---: | ---: |
| Orders, 16K control | 868.4 | 57.3 | 15.25 s | 36.72 s |
| Orders, 16K pairs | 858.6 | 56.7 | 15.25 s | 37.11 s |
| Code, 32K control | 809.9 | 44.3 | 19.62 s | 63.56 s |
| Code, 32K pairs | 785.9 | 42.2 | 20.51 s | 65.94 s |

One fresh request per build per prompt, candidate first on orders and control first on code. The 35B runs loaded one worker at a time and used depth three, the optional Qwen4 MTP plugin with replay, a 65,536-row draft shortlist and 1,024 outputs. Timings include FP32 score audits and exclude loading. All IDs, text, retained score hashes, prompt boundaries, proposal counts, verification widths and rejection counts matched direct references or the matched verifier control as applicable. The change affects multi-output graphs only. Prompt variation and the small decode differences warrant more trials before attributing them to a kernel.

At 90 generated tokens/s, the 1,023 tokens after the first allow **11.37 seconds for all decode work**. On the orders control the target alone took 15.25 seconds. The 1,600 prompt tokens/s goal allows 10.24 seconds for orders, versus 18.87 measured. A faster verifier cannot close the prompt gap on its own.

| Smaller model | Copy, paired savings | Code, paired savings |
| --- | ---: | ---: |
| Qwen2.5 1.5B Q5_K_M | 1.63% | 0.80% |
| Qwen3.5 0.8B | −0.26% | −0.20% |
| SmolLM2 360M | 0.10% | −0.19% |

Five alternating pairs per case compared the same lookup work in two resident workers with cache reuse disabled, 64 outputs and a 4,096-token context. The percentages are median paired reductions in complete request time. Qwen3.5 and SmolLM2 are fallback controls. Only Qwen2.5 exercises Q5_K here. The untimed warmups checked the full score digest. Every timed answer matched stock IDs and text. The candidate also passed nine structured, multilingual and code tasks and 21 forced rejections across all three models. [Regression checks](../tests/test_gguf_weight_reuse.py) bind the measurements to the earlier score references.

## What changed inside the kernels

**Q5_K dense projections.** Each SIMD group handles four weight rows and uses two-component FP32 accumulators for two independent token columns. Eligible graphs score four or eight outputs. Dispatch checks the matrix shapes, quantization, row alignment and strides. The small test matrix includes short K, a partial K iteration, uneven output rows and three-token fallback. The selected variant matched all seven output digests. Explicit packed-byte load variants changed FP32 results and stay outside the engine.

| Isolated batch of projections | Control | Four rows, two tokens | Time saved |
| --- | ---: | ---: | ---: |
| 8 × (2,048 inputs, 12,288 outputs, 4 tokens) | 2.902 ms | 2.730 ms | 5.9% |
| 6 × (4,096 inputs, 8,192 outputs, 4 tokens) | 2.858 ms | 2.709 ms | 5.2% |
| 16 × (1,024 inputs, 4,096 outputs, 4 tokens) | 1.289 ms | 1.075 ms | 16.6% |
| 8 × (2,048 inputs, 4,096 outputs, 8 tokens) | 2.210 ms | 1.864 ms | 15.7% |

**Routed experts.** The Q4_K experiment uses two 16-lane halves to read the same compressed weight row for different tokens. A second version uses all four halves across two SIMD groups when an expert occurs exactly four times. Both preserve the original reduction lane positions. The table measures the complete ordered gate, up, SwiGLU, down and weighted reduction graph with six independent weight banks. Each block uses four tokens, eight routes per token and 2,048 × 512 expert matrices. Mixed routes contain 21 distinct experts. Shared routes contain eight. [Observed Qwen4 overlap](QWEN4_VERIFIER.md#expert-reuse-and-short-q4-projections) is closer to mixed.

| Ordered expert block | Mixed | Shared |
| --- | ---: | ---: |
| Two-way control | 1.913 ms | 1.699 ms |
| Two-way sharing, eight rows | 1.941 ms | 1.623 ms |
| Four-way control | 1.921 ms | 1.692 ms |
| Four-way sharing, eight rows | 1.931 ms | 1.653 ms |

All twelve cases matched for each down-projection schedule. These experiments use separate controls. The four-way comparison used four alternating rounds. Other screens used two. The Q4_K variants remain in validation because the mixed-route results gave no consistent improvement.

**Rejected experiments.** Sharing IQ4_XS decoded values between tokens and using a paired codebook changed FP32 outputs. A shuffle-based IQ4_XS codebook preserved outputs but more than doubled mixed-block time. Three Q6_K variants that changed load or activation order also changed scores. Remapping lanes and restoring their order before reduction matched the controls but slowed the full output projection from 4.47 to 4.58 ms. Rejected kernels are isolated in validation builds. The engine builder exposes only the exact Q5_K candidate from this round.

## Reproduce

Use the [build prerequisites and stock fixtures](VERIFICATION_SCHEDULES.md#build-and-reproduce) with a new directory for each build. To reproduce the long runs add `--plugin qwen4-mtp` on both sides and run [the fixture audit](NATIVE_ENGINE.md#optional-qwen4-plugin) separately in each. Use the paired comparison below only on models small enough to fit twice.

```sh
for mode in q6-q8 q5-q6-q8; do
  python -m validation.gguf.build_engine --source "$src" --release "$release" \
    --out "$work/$mode" --verification "$mode"
done
python -m validation.gguf.compare_verifiers --model "$small" \
  --control "$work/q6-q8" --candidate "$work/q5-q6-q8" --output "$work/pairs.json"

for suite in experts down q5 stream; do
  python -m "validation.gguf.build_verify_$suite" --source "$src" --release "$release" \
    --out "$work/$suite"
  python -m validation.gguf.screen_schedules "verify-$suite" "$work/$suite" \
    "$work/$suite.json" --rounds 2
done
```

Use four rounds for a longer down-projection screen. See the `failures` field for rejected variants. Only results that match the control on every case contribute to the timing summary.
