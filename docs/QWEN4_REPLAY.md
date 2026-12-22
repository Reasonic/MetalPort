# Recurrent state replay on Apple M5

This validation experiment measures MetalPort's recurrent state updates on an M5 with 32 GB of unified memory. The installed GGUF runner remains unchanged. All runs below use a single model or synthetic tensors.

## What changed on Metal

A recurrent layer needs a state that reflects only the tokens accepted so far. Reserving rollback slots previously disabled MetalPort's four-row optimization even on the first prompt batch with no history. The [new kernel](../validation/gguf/replay.metal) reconstructs each sequence's accepted state, handles different acceptance counts per sequence and keeps provisional tokens out of the committed cache. It shares loads across four rows and retains the original reduction order. Dispatch uses tensor layout, scalar gating and a 128-wide state. Channel gates and smaller states retain the previous path.

[Four alternating rounds](../evidence/qwen4/metalport-layouts.json) matched all nine FP32 output and state checks. The 2,048-token recurrent operation with replay enabled fell from 17.53 to 5.29 ms. The short verification operation only fell from 0.234 to 0.229 ms. A 3.31× gain on one operation cannot deliver the same gain across the model.

The following experiments stayed out of the installed runtime.

- Expanding Q5 and Q8 weights into temporary tiles matched all 14 checks. The large Q5 case took 25.2–25.9 ms against 8.4 ms. Reordering activations alone took 8.19 against 8.23 ms. Casting early changed seven outputs and failed the gate.

## Checks on other models

We ran the same orders task at 512 and 2,048 input tokens with 64 generated tokens. All 80 modified-backend responses across the four panels matched stock IDs and text, including warmups and two additional n-gram configurations on Qwen3.5. The n-gram runs had zero proposals. [Timings, settings and hashes](../evidence/qwen4/metalport-transfer.json) · [Reproduction](../validation/gguf/README.md#replay-and-layout-checks)

| Model at 2,048 input tokens | Stock | Packed | Parallel |
| --- | ---: | ---: | ---: |
| [Qwen3.5-0.8B Q8](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0) | 4,574 | 5,573 | 5,635 |
| Qwen3.5 with replay forced on both modified builds | 4,724 | 3,991 | 4,746 |
| [Qwen2.5-1.5B Instruct Q5](https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/tree/9eadc66189c7641e1ddd226b8267a9119b2ce2d4) | 2,397 | 2,796 | 2,876 |
| [SmolLM2-360M Instruct Q8](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/tree/593b5a2e04c8f3e4ee880263f93e0bd2901ad47f) | 8,902 | 9,184 | 9,179 |

Values are median prompt tokens/s from three timed runs per configuration in fixed order. The second Qwen3.5 panel used a validation-only context with three rollback slots. Logs confirmed replay on both modified builds, with no speculative guesses. This exercises prompt processing and single-token updates. Synthetic tensor tests cover nonempty history. The two dense models check the fallback.
