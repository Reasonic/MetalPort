# DFlash2 draft: licence and trial

Trial of 27 December 2026. This replaces earlier notes that exclude DFlash2. MetalPort does not use Splash's code or services.

## Source and licence

- Draft: [incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2), revision `c57d1bbcaafd9d1f76926faeec721d46328d4272`, fine-tuned by Inco AI on long-context data from [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
- `model.safetensors`, 790,326,328 bytes, SHA-256 `9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1`. It matches the published hash.
- Both repositories carry the Apache License 2.0 with the official wording. RadixArk added its licence on 7 December and [confirmed it](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/discussions/1). The [original DFlash code](https://github.com/z-lab/dflash) is MIT.
- If MetalPort ever redistributes the weights or a converted copy: include the licence, keep copyright notices (Copyright 2026 RadixArk), credit both authors and state our changes. MetalPort does not ship the weights today.
- Unknown: the training data is not described, and a short web search found no patent notice, which does not prove there is none. This is not legal advice. Drafts for other models have their own licences and need their own check.

## Method credit

DFlash: Chen, Liang and Liu, "DFlash: Block Diffusion for Flash Speculative Decoding", ICML 2026. DFlash 2: Inco AI, "DFlash 2: Keep Drafting Parallel", August 2026, https://inco.ai/blog/dflash2/.

## Results

Tested on the M5 Max on 27 December 2026. **Not adopted.** The draft runs correctly in the real engine, but requests get slower on average. Native MTP with three proposals stays the default.

Mean time for a whole request against native MTP 3 on the same Metal kernels, over 14 prompts (12 fresh ones plus the 16K and 32K benchmark prompts). A plus means slower.

| Kernels | DFlash2, 3 or 7 tokens | Faster in | Taking turns with MTP | Faster in |
|---|---:|---:|---:|---:|
| Exact, first job | +6.7% | 1 of 14 | not run | |
| Exact, second job | +6.5% | 1 of 14 | +4.0% | 0 of 14 |
| Optional matrix-tile verification, one round | +4.6% | 4 of 14 | +3.4% | 3 of 14 |

- **Correctness:** at fixed lengths 3 and 7, token IDs, text and score hashes matched the reference at 16K and 32K. The later 3-or-7 and turn-taking modes were checked for identical tokens only.
- **Tokens per step at length 7, DFlash2 / MTP:** 4.85 / 4.76 at 16K and 2.60 / 3.35 at 32K.
- **Why 32K is weak:** the draft sees only the last 2,048 tokens. When the needed token pair was last seen further back, its first token was right 73% of the time, against 91% for MTP. No wiring fault was found.
- **Break-even (calculated):** checking eight tokens would have to take under 23.8 ms at 16K and 13.6 ms at 32K. The exact kernels take about 26.4 ms at 16K, and the matrix tiles 19.3 ms.
- **What could change the verdict:** a much cheaper eight-token check, or a draft that sees more context.

Code: `validation/gguf/build_t_draft_engine.py`, `t_draft_plugin.h`, `t_draft_convert.py`. Fresh prompts: `t_draft_fresh.py`. Raw logs are kept locally only.
