# Qwen4 decoding and shared context on the M5

See [the IQ4 follow-up](QWEN4_IQ4_TUNING.md) for ten trials using the same b13044 runner and weights as the RTX comparison.

**Caching shared chat context cut Qwen4 follow-up time by about two thirds.** Both Qwen4 quantizations and SmolLM2 matched all 27 paired responses. One-token speculative decoding also passed all 18 comparisons on IQ2. It changed the IQ1 story output.

The first comparison used the same M5, 32 GB unified memory, [llama.cpp b13005](https://github.com/ggml-org/llama.cpp/releases/tag/b13005) and [UD-IQ1_S weights](QWEN4_BENCHMARK.md#reproduction) as the original native Metal baseline. The tools orchestrate existing llama.cpp features separately from MetalPort CUDA translation. No new quantized MoE kernel or universal speedup is claimed. The [runner and instructions](../validation/gguf/README.md) are reusable across compatible GGUFs.

## Repeated questions on a shared document

The same synthetic inventory report went into a fixed system message. Each independent user message asked a different question about cost, volume or data checks. We used one server slot, 64 generated tokens, three passes through the questions and a fresh comparison for every hit. The benchmark compares token IDs from [llama-server](https://github.com/ggml-org/llama.cpp/blob/b13005/tools/server/README.md) including reasoning tokens. The first request and server startup are excluded from the follow-up medians.

| Model | Restored tokens | Fresh | Reused | Speed ratio | Exact pairs |
|---|---:|---:|---:|---:|---:|
| [Qwen4-35B-A3B UD-IQ1_S](../evidence/gguf/qdoc.json) | 2,079 | 4.501 s | 1.515 s | 2.97× | 9/9 |
| [Qwen4-35B-A3B UD-IQ2_XXS](../evidence/gguf/iq2-doc.json) | 2,079 | 4.688 s | 1.626 s | 2.88× | 9/9 |
| [SmolLM2-360M-Instruct Q8_0](../evidence/gguf/sdoc.json) | 2,219 | 0.554 s | 0.309 s | 1.79× | 9/9 |

The speedup comes from skipping repeated prompt processing. Median IQ1 prompt time fell from 3,095 ms to 110 ms, while the initial request still took 4.51 s. The two tokenizers produce different lengths for the same text. The tests measure three distinct questions repeated three times. They cannot guarantee equivalence on unseen inputs.

**Boundary choice mattered.** Appending tokenized questions directly to a 2,048-token prefix gave [one exact Qwen4 pair out of three](../evidence/gguf/qshared.json). Reducing the logical batch to 512 with zero minimum checkpoint spacing gave two out of three. [SmolLM2 matched on both raw settings](../evidence/gguf/sshared.json). The reusable command uses separate chat messages and requires explicit `--reuse`. It never silently enables speculative decoding.

## Decoding without prefix reuse

Each row below uses the median of three 128-token greedy generations per prompt. The plain control was repeated at the end. The faster control by summed median wall time sets the baseline for each suite. In the raw suite, the initial control was slower, so using it would have overstated the gain. The [earlier synthetic 47.28 tokens/s](QWEN4_BENCHMARK.md) measured a different workload.

| [Raw completions](../evidence/gguf/qwen4.json) | Prose tok/s | Code tok/s | After 4K tok/s | Exact runs | Wall speed ratio |
|---|---:|---:|---:|---:|---:|
| Plain, final control | 47.32 | 47.59 | 45.79 | 9/9 | 1.00× |
| One draft token | 58.35 | 56.98 | 55.05 | 9/9 | 1.05× |
| Two draft tokens | 70.09 | 69.20 | 65.91 | 6/9 | 1.15× |
| N-gram drafting | 78.96 | 47.53 | 45.94 | 9/9 | 1.08× |
| Microbatch 1,024 | 47.55 | 47.65 | 46.00 | 9/9 | 1.02× |

The faster N-gram result relied on repeated prose. No drafts were accepted on the code or inventory tasks. The larger microbatch improved 4K prompt processing from 626 to 645 tokens/s. These wall speed ratios use sums of median client request times, including prefill, and exclude server startup.

| [Chat template](../evidence/gguf/qwen4-chat.json) | Reasoning tok/s | Programming tok/s | Writing tok/s | Exact runs | Wall speed ratio |
|---|---:|---:|---:|---:|---:|
| Plain, initial control | 47.67 | 47.41 | 47.50 | 9/9 | 1.00× |
| One draft token | 55.69 | 53.50 | 53.70 | 6/9 | 1.12× |
| Three draft tokens | 66.27 | 53.92 | 54.63 | 3/9 | 1.19× |
| N-gram drafting | 47.12 | 49.44 | 46.54 | 6/9 | 1.00× |

The one-token configuration changed the story on every repetition. The three-token version also changed the reasoning task. N-gram drafting changed the programming result. Output differences do not establish a drop in answer quality, but they fail an exact-output requirement. Both plain controls produced identical tokens across all prompts. The cross-suite selection therefore keeps plain decoding.

On [SmolLM2](../evidence/gguf/smollm2.json), N-gram drafting with a microbatch of 1,024 increased code generation from 231.60 to 252.02 tokens/s. The suite speed ratio was only 1.024×. The tool retained the default. The [publisher's Q8_0 file](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/tree/593b5a2e04c8f3e4ee880263f93e0bd2901ad47f) had SHA-256 `48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201`.

## Higher-precision Qwen4 transfer

The 23.40 GB [Unsloth UD-IQ2_XXS checkpoint](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-IQ2_XXS) uses the same embedding shard. The one-token draft path reproduced **18 of 18** greedy outputs, matching all 128 generated token IDs on each trial against this quantization's own baseline. This covers six unique inputs repeated three times. The comparison does not measure quality relative to full precision. A [later benchmark with UD-IQ4_XS](QWEN4_BENCHMARK.md) compares 4K and 16K requests with published RTX results.

| Input | Plain tok/s | One draft tok/s | Plain wall time | One draft wall time |
|---|---:|---:|---:|---:|
| Prose | 43.84 | 50.62 | 3.087 s | 2.707 s |
| Python completion | 44.01 | 54.98 | 3.082 s | 2.509 s |
| Inventory, 4K tokens | 42.33 | 50.86 | 9.522 s | 9.675 s |
| Reasoning | 44.12 | 52.25 | 3.090 s | 2.658 s |
| Programming | 44.11 | 50.89 | 3.082 s | 2.710 s |
| Writing | 44.21 | 53.11 | 3.068 s | 2.600 s |

Summed median wall time fell from 24.93 to 22.86 seconds across [raw completions](../evidence/gguf/iq2-raw.json) and [chat](../evidence/gguf/iq2-chat.json), a reduction of 8.3%. The 4K prompt took 1.6% longer overall even with faster generation. Each IQ2 configuration used a single server launch with three passes. No second plain launch was included for IQ2. Timings are local observations, subject to warmup and device load.

The cross-suite selector picked one-token MTP for IQ2 and plain decoding for IQ1. Use `--mtp` explicitly in the [local command](../validation/gguf/README.md#higher-precision-transfer) to try it. The equivalent llama.cpp arguments are `--spec-type draft-mtp --spec-draft-n-max 1`. These results do not justify changing other models' defaults. [Device placement](../evidence/gguf/placement.json) was checked against the Metal logs. All Qwen4 trials reported 42/42 layers offloaded, with a separate CPU embedding mapping. SmolLM2 reported 33/33 layers offloaded.
