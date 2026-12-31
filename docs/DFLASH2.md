# DFlash2 draft: licence and trial

Trials of 27 and 31 December 2026. This replaces earlier notes that exclude DFlash2. MetalPort does not use Splash's code or services.

## Source and licence

- Draft: [incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2), revision `c57d1bbcaafd9d1f76926faeec721d46328d4272`, fine-tuned by Inco AI on long-context data from [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
- `model.safetensors`, 790,326,328 bytes, SHA-256 `9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1`. It matches the published hash.
- Both repositories carry the Apache License 2.0 with the official wording. RadixArk added its licence on 7 December and [confirmed it](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/discussions/1). The [original DFlash code](https://github.com/z-lab/dflash) is MIT.
- If MetalPort ever redistributes the weights or a converted copy: include the licence, keep copyright notices (Copyright 2026 RadixArk), credit both authors and state our changes. MetalPort does not ship the weights today.
- Unknown: the training data is not described, and a short web search found no patent notice, which does not prove there is none. This is not legal advice. Drafts for other models have their own licences and need their own check.

## Method credit

DFlash: Chen, Liang and Liu, "DFlash: Block Diffusion for Flash Speculative Decoding", ICML 2026. DFlash 2: Inco AI, "DFlash 2: Keep Drafting Parallel", August 2026, https://inco.ai/blog/dflash2/.

## Results

### 31 December 2026, M4 Max: the draft got the wrong input

**The draft guesses better than the trial below shows.** Splash keeps 3.9 / 3.9 / 3.2 tokens per step on three texts with this same draft model and at most eight rows. We kept 2.5 / 2.7 / 2.2, and so did llama.cpp's own server (2.7 / 2.3 / 2.2). The cause is what Qwen4 hands over. It keeps four streams between its layers. llama.cpp gives the draft their plain average. The draft guesses better from the signal that the next layer's attention reads.

| Handed to the draft | Steps for 256 tokens: code / JSON / a story |
|---|---:|
| Nothing (all zero) | 246 / 244 / 254 |
| One stream alone, the best of four | 137 / 123 / 132 |
| Plain average, as in llama.cpp | 103 / 94 / 116 |
| Average of the streams at the same scale | 90 / 78 / 103 |
| **What the attention reads** | **80 / 76 / 95** |
| The same, one layer earlier | 113 / 111 / 118 |
| The same, one layer later | 141 / 122 / 140 |
| What the experts of the same or the next layer read | 104 to 129 |

Seven guesses checked in every step, one run each. The outputs do not depend on it: the target checks every token. [`build_t_qwen4_draft`](../validation/gguf/build_t_qwen4_draft.py) builds it into both modes with `build_modes --pieces`. We found this by trying, not from the trainers' code, so another draft for Qwen4 may need another signal.

**Speed on the M4 Max, fast mode,** tokens/s for code / JSON / a story, one run:

| Draft | Guesses | Tokens/s | Step |
|---|---:|---:|---:|
| The model's own predictor (MTP), today's setting | 3 | 105 / 122 / 101 | 24 to 25 ms |
| DFlash2 in 8 bits | 3 | **113 / 117 / 108** | 23.5 ms |
| DFlash2 in 8 bits | 5 | 113 / 116 / 91 | 28 ms |
| DFlash2 in 8 bits | 7 | 109 / 112 / 91 | 30 ms |
| Splash 1.9.2, three rounds | up to 15 | 207 / 188 / 157 | about 20 ms |

`t_draft_convert.py ... q8` writes the draft in 8 bits: 561 instead of 801 MB, 4.2 instead of 4.9 ms per pass. In exact mode the own predictor stays faster (83 / 97 / 74 against 82 / 84 / 73).

**What is left is the price of a check.** Eight rows take us 26 ms without the draft. Splash's log gives 18.9 ms for a whole step of eight rows and 24.9 for sixteen. At its price our guesses would give about 140 to 170 tokens/s (calculated). None of the existing kernel parts (`MP_M2_NO`) changes the time of eight rows. About a third of it goes to the experts, the rest to many small operations.

The trial below ran with the plain average, so its verdict has to be checked again on an M5.

### 27 December 2026, M5 Max

**Not adopted.** The draft runs correctly in the real engine, but requests get slower on average. Native MTP with three proposals stays the default.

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
