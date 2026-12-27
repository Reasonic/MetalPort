# Qwen4 affine Q4 weight reuse on M5 and M2

[M2 results and compact tiles](M2.md) · On the M2, compact tiles improved two-input QKV throughput by 1.54× over the previous reuse kernel. At 2,048 inputs the gain was 1.04×. The M5 measurements below use the original reuse policy.

[Paired MLX experts on M2](M2.md#paired-mlx-experts-on-m2) · At 2,048 tokens the opt-in Metal kernel reduced routed expert time by 31% compared with MetalPort's existing ordered MLX path. The measured operation includes all three projections and restores the caller's slot order.

[FP8 replication](../fp8_reuse/README.md) · [Measurements](../../evidence/engine/affine-reuse/) · [Checkpoint details](../../docs/INFERRAX_M5.md)

We tested the LM Studio Qwen4-35B-A3B-MLX-4bit checkpoint at revision `6a3a6ed7b4200b658fb10b690d869272e93cb598` on a base M5 with 10 GPU cores and 32 GB unified memory. Layers 0 and 38 use affine 4-bit packed weights with BF16 scales and biases for groups of 64 inputs. We kept these tensors intact. The usual UD-IQ4_XS GGUF uses Q5_K for its main packed QKV/gate projection and different expert layouts. The two opt-in paths below leave GGUF and default inference unchanged.

These are isolated operations on actual checkpoint weights with generated inputs and routes. Each row compares two implementations on the same Mac, with the same data, dtype and output layout. Timings include synchronization. Each speedup divides two medians from 12 alternating pairs with weights already resident. We check exact output bytes outside the timed region. No claim about full-model tokens per second, naturally occurring route frequencies or answer quality follows from these measurements.

## Metal with FP32 activations

[AffineQ4Linear and AffineQ4Expert](../../metalport/affine_q4.py) share a [Metal shader](../../metalport/affine_q4.metal). Its control computes one output row for one input vector. With `reuse=True`, one SIMD group decodes each packed word once for up to four input vectors and reuses the activation loads across two output rows. The lane assignment, FP32 multiply-add sequence and reduction order stay fixed. The kernel masks tail stores. A single vector uses the control. A complete SwiGLU expert also skips reuse on two vectors because padding three projections did not pay off.

| Operation | Inputs | Layer 0 control → reuse (ms) | Speedup | Layer 38 control → reuse (ms) | Speedup |
|---|---:|---:|---:|---:|---:|
| QKV 2,048 → 8,192 | 4 | 0.264 → 0.128 | 2.07× | 0.265 → 0.128 | 2.06× |
| QKV | 2,048 | 121.984 → 48.393 | 2.52× | 121.096 → 48.028 | 2.52× |
| Z 2,048 → 4,096 | 2,048 | 59.008 → 23.315 | 2.53× | 59.021 → 23.331 | 2.53× |
| One expert | 4 | 0.084 → 0.065 | 1.30× | 0.086 → 0.066 | 1.31× |
| One expert | 64 | 0.784 → 0.456 | 1.72× | 0.783 → 0.459 | 1.71× |

The table uses PyTorch 2.14.0 on [layer 0, expert 17](../../evidence/engine/affine-reuse/m5-final-0-214.json) and [layer 38, expert 187](../../evidence/engine/affine-reuse/m5-final-38-214.json). The full expert includes gate and up, SiLU, elementwise product and down with hidden width 512. A 2,048-token prompt with eight selections per token across 256 experts averages 64 assignments per expert. This isolated test excludes routing. Including [layer 0 on 2.9.1](../../evidence/engine/affine-reuse/m5-final-0-29.json), all 93 cases matched the control exactly. The maximum relative L2 error against independent unpacking and sampled FP64 products was below 1.75 × 10⁻⁷.

Use CPU uint32 packed weights and BF16 scale and bias matrices to construct `AffineQ4Linear(weight, scales, biases)`. Call `projection(x, reuse=True)` or `AffineQ4Expert(gate, up, down)(x, reuse=True)` in `torch.inference_mode()` with an FP32 MPS matrix. The harness demonstrates loading the original tensors. Both controls default to off for reuse.

## MLX with BF16 activations

[The MLX helper](../../metalport/mlx_q4_experts.py) sorts assignments by expert, passes token row indices directly to the original gather operations and restores slot order after down projection. It keeps MLX's original arithmetic even when expert IDs are ordered. The comparison uses MLX 0.32.5 with three ordinary unordered `gather_qmm` calls, the same SiLU expression and eight distinct choices per token. It includes bounds validation, sorting and restoring slots on the optimized path. Both paths exclude router selection and final mixing. The starting point is an unordered implementation. Callers already grouping expert work may see different results.

| Routing | Tokens | Layer 0 control → reuse (ms) | Speedup | Layer 38 control → reuse (ms) | Speedup |
|---|---:|---:|---:|---:|---:|
| Uniform | 32 | 3.583 → 2.851 | 1.26× | 3.582 → 2.854 | 1.26× |
| Uniform | 128 | 13.918 → 7.651 | 1.82× | 13.620 → 7.626 | 1.79× |
| Uniform | 512 | 53.891 → 26.041 | 2.07× | 54.032 → 26.110 | 2.07× |
| Uniform | 2,048 | 216.018 → 99.153 | 2.18× | 220.534 → 99.330 | 2.22× |
| Skewed | 32 | 3.241 → 2.359 | 1.37× | 3.185 → 2.321 | 1.37× |
| Skewed | 128 | 12.314 → 7.686 | 1.60× | 12.089 → 7.470 | 1.62× |
| Skewed | 512 | 48.696 → 26.118 | 1.86× | 47.858 → 25.792 | 1.86× |
| Skewed | 2,048 | 192.002 → 97.522 | 1.97× | 192.430 → 97.597 | 1.97× |

Uniform routing samples all 256 experts. In the skewed test each token has six choices from the same 16 experts and two from the other 240. Both tests use the entire expert bank for that layer. At 2,048 tokens each path computes 16,384 assignments. The result retains the slot dimension so the original caller can combine routing weights in its original order.

The final policy matched all 44 original outputs byte for byte. It reordered 28 workloads and won all 336 timed pairs on those workloads. The other 16 cases exercised the caller fallback. Raw measurements cover [uniform layer 0](../../evidence/engine/affine-reuse/m5-policy-0-0.json), [uniform layer 38](../../evidence/engine/affine-reuse/m5-policy-38-0.json), [skewed layer 0](../../evidence/engine/affine-reuse/m5-policy-0-1.json) and [skewed layer 38](../../evidence/engine/affine-reuse/m5-policy-38-1.json).

```python
from metalport.mlx_q4_experts import try_routed_q4_swiglu

# x is BF16 [tokens, width]. routes is uint32 [tokens, slots].
# Each bank contains (uint32 weights, BF16 scales, BF16 biases).
slots = try_routed_q4_swiglu(x, routes, gate, up, down)
if slots is None:
    slots = original_experts(x, routes)
```

Use this only for matching affine group-64 SwiGLU math. Below 256 assignments the helper returns immediately so small batches avoid an extra host synchronization. This threshold was measured on the M5. The ungrouped control remains available through `routed_q4_swiglu(..., reuse=False)`.

### Rejected alternatives

- Setting MLX's `sorted_indices=True` with materialized sorted activations changed output bits at 128, 512 and 2,048 tokens on both layers. The runner discarded those timings. Grouping by index alone preserved the original results.
- Joining the dense QKV and Z projections in advance gave 1.00× and 1.02× at 2,048 tokens. Joining gate and up did not consistently help either. Neither merge is enabled. See the [layer 0](../../evidence/engine/affine-reuse/m5-mlx-0.json) and [layer 38](../../evidence/engine/affine-reuse/m5-mlx-38.json) experiments. Native MLX BF16 dense execution remains much faster in absolute time than our FP32 Metal control and candidate. Their different arithmetic prevents a direct speedup comparison.

## Reproduce

Use an idle Apple GPU and a local checkpoint. From the repository root run the following commands. For the second layer change the layer and expert arguments to 38 and 187, respectively. Use fresh output paths for each run.

```sh
METALPORT_TEST_Q4_MPS=1 PYTORCH_ENABLE_MPS_FALLBACK=0 python -m unittest discover -s tests -p 'test_affine_q4*.py'
PYTORCH_ENABLE_MPS_FALLBACK=0 python -m validation.affine_reuse.measure "$MODEL" metal.json --layer 0 --expert 17
python -m validation.affine_reuse.measure_mlx "$MODEL" uniform.json --layer 0 --dispatch
python -m validation.affine_reuse.measure_mlx "$MODEL" skew.json --layer 0 --dispatch --skew
python -m validation.affine_reuse.measure_mlx "$MODEL" alternatives.json --layer 0
```

The scripts retain timing samples and hashes, never checkpoint tensors. For the unguarded-by-size routing experiment use `--ordered` instead of `--dispatch`. Small Metal samples average five calls per timing and small MLX samples average three, through 32 input vectors. Larger samples time one call. The Metal oracle checks the first, middle and last input against a separately unpacked CPU projection. Every timed group's last output is checked in full.
