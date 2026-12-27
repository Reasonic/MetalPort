# What MetalPort can learn from Inferrax dense projections

[Comparison protocol](../benchmarks/comparison/INFERENCE.md) · [Our M5 profile](COMPONENT_PROFILE.md) · [Rust replay measurements](../validation/rust_layer/README.md)

Source review of [Inferrax revision 73e8659](https://github.com/erfanzar/inferrax/tree/73e865941808c9824c820388ad6aa9ae50ac0fb4). The separate [M5 study](INFERRAX_M5.md) runs this revision locally. Performance numbers for MetalPort below come from earlier M5 experiments.

## What the published numbers establish

The [Qwen4 results](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/BENCHMARKS.md#L28-L44) compare whole engines on an M5 Max with an affine 4-bit checkpoint. Ordinary greedy decoding was about 2.2× MLX on the coding example. First token latency was higher. Neither metric isolates a matrix multiply.

The reported prompts were 41 and 54 tokens. The [Qwen4 long-prompt entry point](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/src/qwen4/prefill.rs#L21-L31) defaults to 64 tokens and [checks layer state and device support](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/src/qwen4/prefill.rs#L112-L145). With the reported counts and default settings, neither example reaches that path. Verify actual token counts, settings and dispatched kernels when reproducing.

## Three distinct strategies

| Situation | What Inferrax does | What it saves |
| --- | --- | --- |
| Native 4-bit group-64 Qwen4 prefill | [Dispatch](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/native/prefill.inc#L371-L450) chooses a [64 × 64 × 64 kernel](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/native/prefill.metal#L219-L275). Four SIMD groups alternate between two on-chip weight tiles totaling 16 KiB. Inputs are FP16 and the accumulator is FP32. | Expands only the needed tile, keeps partial results on chip and avoids repeated global writes of unpacked weights. |
| Generic quantized prefill | For eligible formats and at least 128 inputs, the [selector](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/native/quant.inc#L425-L454) can pick [128 tokens × 64 outputs × 32 input channels](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/native/quant.metal#L1958-L2048). Two weight buffers occupy 8 KiB. | Reuses each expanded weight across twice as many tokens as a 64-token tile. Halving the input slice also doubles the number of steps. The net improvement must be measured. |
| Short verification and decode | [Specialized row kernels](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/native/linear.metal#L677-L780) reuse weights and activations. The [dispatcher](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/native/linear.m#L828-L914) can split a long dot product among multiple SIMD groups when output rows are scarce. [Compatible projections](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/native/linear.m#L1046-L1085) can share a launch. | Reduces repeated reads, exposes more parallelism on narrow outputs and saves dispatches. Sharing a launch alone does not guarantee sharing all input loads. |

A separate opportunity is to **prepare the input once at its producer**. The [normalization and mixing kernels](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/native/prefill.metal#L603-L695) emit a half-precision view alongside the ordinary result. [Several downstream projections](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/native/prefill.inc#L769-L784) read that same view. The native 4-bit prefill kernel ignores its group-sum argument. Avoid paying for sums without an active consumer.

## Priorities for MetalPort

**M5 Max follow-up.** The b13044 tensor path used by `neighborPlan2` already shares each Q5_K panel across **128 prompt tokens**. The pinned shader sets the token dimension to 16 × 4 × 2, with 64 weight rows and 64 input channels per step. The [existing layout check](../validation/gguf/build_reorder.py) also requires a 128-token tile. A 32-channel experiment would change the input step and synchronization cost without increasing token reuse. Defer it until profiling shows a reason to split that dimension.

1. **Trace FP16 input reuse before adding a conversion.** Count actual eligible consumers of each normalized activation. For consumers already rounding identically, emit the half view in the producer. Preserve FP32 for every other consumer and include scratch and conversion in total latency. A 2,048 × 2,048 half view costs 8 MiB. [Expert input staging](QWEN4_STAGING.md) gives us a related implementation. The [earlier shared-input study](SHARED_PROJECTIONS.md) shows how few products may actually qualify.
2. **Specialize narrow projections separately.** Test cooperative reductions at one and four tokens only on underoccupied shapes. The 12,288-output Qwen4 matrix is wide. MetalPort already processes four rows at a time in its Q5_K verification path. Our [earlier mixed projection screen](PROJECTION_SEARCH.md) saved only 1.77% across five shapes. Check graph coverage before extending it.

Skip a repeat of [double buffering alone](QWEN4_METALPORT.md#kernel-checks), which saved 0.3% on large Q5 and lost 0.7% on medium Q5. [Persistent expanded panels](DENSE_PANELS.md) also increased latency. Avoid activation requantization and approximate [two-half reconstruction](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/native/linear.metal#L1829-L1845) under the bitwise quality requirement.

**Acceptance.** Use the same GGUF weights and exact tensor bytes for each candidate. Require fresh paired 16K and 32K requests, identical token work, outputs and retained scores, independent models and forced rollback tests before promotion. Keep dispatch based on shape, precision and device capability.

**Local comparison caveat.** The mixed MLX configuration on this Mac declares 30 six-bit QKV projections with group size 64. The [checkpoint reader](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/src/checkpoint.rs#L809-L821) accepts six-bit metadata. The native prefill branch above explicitly selects four- or eight-bit affine weights. Verify runtime support and fallback before attributing a measurement to either fast path. Keep MLX-versus-GGUF comparisons separate from same-weight kernel results.
