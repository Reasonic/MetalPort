# Qwen4 prompts on the Neural Engine

**Fast mode on an M4 Max with macOS 26 reads Qwen4 prompts of about 4,000 tokens 36% faster when the Neural Engine helps. Not exact, and off by default, see below. `MP_READ_NE=1` turns it on.** Exact mode does not contain this code. Measured on 31 December 2026 with Qwen4-35B-A3B (IQ4_XS) on an M4 Max with 32 GPU cores, 36 GB and macOS 26.5.1. Builder: [build_t_qwen4_pieces.py](../validation/gguf/build_t_qwen4_pieces.py).

## Why it is off

**Requests failed in the check before the merge.** On 31 December 2026 one worker got 23 prompts of 500 to 5,400 tokens after each other, and in 3 of 6 such rows one request ended with "graph execution failed", Metal's error Invalid Resource. The cause is not the Neural Engine but the kept graphs of [build_t_qwen4_graphs.py](../validation/gguf/build_t_qwen4_graphs.py): when drafted steps are queued across a multiple of 256 tokens, a kept graph gets a larger buffer and its old one is freed too early. A test that provokes this fails with kept graphs in both modes, with and without the Neural Engine, and passes without them. They are off now. The Neural Engine comes back when 200 mixed requests in a row have passed with it.

**Short prompts get a little slower.** With drafting, the first visible text of prompts of about 65 tokens came after 205 instead of 198 ms, although they do not use the Neural Engine. The first prompt over 512 tokens in a new worker takes about 150 ms longer, because the models are loaded then.

## What it does

Half of the prompt is on the GPU while the Neural Engine calculates a large product of the other half. It takes three products per layer: the input product of the linear attention (2,048 x 12,288), the query of the full attention (2,048 x 8,192) and the output of both (4,096 x 2,048). The experts stay on the GPU. Prompts under 512 tokens, drafting and writing are not touched.

What is rounded:

- **Weights** of these products to INT8, with one scale for each row. This is the larger error: 2 to 3% of the result in the output products, 0.6 to 0.8% in the two others (medians over the layers, on real inputs).
- **Inputs** to 15 bits with one scale for each token, sent as a high and a low part of 8 bits.

It needs macOS 26, because Core ML takes 8-bit inputs only from there on, and the Core ML models that `models()` in the builder writes into the `share` folder. Without them, on an older macOS or on another chip the GPU reads the prompt as before. On the M5 it is not used.

## Speed

Median of three rounds, builds in turns in one job. "Before" is fast mode of `backend21`, the build that this work started from.

| Prompt | Before | With the Neural Engine | First token |
|---|---:|---:|---:|
| 1,078 tokens | 1,213 tokens/s | **1,438** | 904 → 766 ms |
| 3,994 tokens | 1,290 tokens/s | **1,759** | 3,111 → 2,284 ms |

About 5% of the gain comes from other kernels that fast mode now shares with exact mode, and that do not round. The time to the first visible text, with drafting, at exact lengths, medians of 3 visits without and 2 with the Neural Engine:

| Prompt | Without | With | |
|---|---:|---:|---:|
| 500 to 720 tokens, but for the first one | | | -1 to +2% |
| 820 tokens | 751 ms | 698 ms | -7% |
| 1,070 tokens | 916 ms | 826 ms | -10% |
| 2,045 tokens | 1,605 ms | 1,320 ms | -18% |
| 4,090 tokens | 3,132 ms | 2,444 ms | -22% |
| 5,400 tokens | 4,171 ms | 3,361 ms | -19% |

Peak memory was 22.1 GB with and without the Neural Engine, in one run each of an earlier version.

## Does it cost right answers?

**Not in this test.** The plan and the limit were fixed before the first measurement: at most 3 points fewer right answers, with 95% confidence. [t_qwen4_questions.py](../validation/gguf/t_qwen4_questions.py) asks 1,080 questions about 60 new texts of about 4,000 tokens. Each arm got the same questions, and all of them ran to the end.

| | Right of 1,080 | Difference, 95% range | Right → wrong | Wrong → right |
|---|---:|---:|---:|---:|
| llama.cpp | 643 (59.5%) | | | |
| Fast mode with the Neural Engine | 650 (60.2%) | +0.65 points, -0.79 to +2.09 | 33 | 40 |
| llama.cpp with its first two layers on the processor | 640 (59.3%) | -0.28 points, -1.76 to +1.20 | 44 | 41 |

The range counts texts, not questions, because questions about one text are not independent. The last row is for comparison: a change that llama.cpp makes itself when a model does not fit on the GPU.

**What the test cannot say:**

- The answers are single words or numbers about lists, orders, rooms and small programs. Long answers, reasoning in steps and other languages are not tested.
- No text is longer than 4,096 tokens.
- Questions about swapped objects were left out after the pilot, because llama.cpp got only 6 to 13% of them right. That rule was fixed beforehand.
- The questions themselves are read on the GPU. Only the text is rounded.
- They ran on the version before the last change to the waiting between the two chips. Its scores are bit-equal in the 90 answers that were compared.

## How often the next word changes

Against llama.cpp, 5 pieces of 4,096 tokens from public documentation and source code of llama.cpp, one run each:

| | Documents: same top choice | KL | Code: same top choice | KL |
|---|---:|---:|---:|---:|
| Batches of 512 tokens instead of 2,048 | 100.0% | 0 | 100.0% | 0 |
| The prompt in two halves, without the Neural Engine | 100.0% | 0 | not measured | |
| One product of one layer rounded to 16-bit floats | 97.2% ± 0.2% | 0.010 | 99.2% ± 0.1% | 0.002 |
| llama.cpp with its first two layers on the processor | 95.5% ± 0.2% | 0.029 | 98.7% ± 0.1% | 0.006 |
| **Fast mode with the Neural Engine** | **95.3% ± 0.2%** | 0.029 | **98.5% ± 0.1%** | 0.006 |

**So the most likely next word differs in 4.7% of the positions on documents and in 1.5% on code.** This model reacts strongly to any small change, and a single rounded product already moves 2.8%. That is why the first bar, the same top choice in 98.5% of the positions, was given up for documents and replaced by the questions.

Perplexity changed by about -0.7% on documents and -0.2% on code. Both are calculated: the tool shows +0.29% and +0.10% even for equal results, and that is taken off. The raw values are -0.45% ± 0.37% and -0.15% ± 0.14%.

## What did not help

- **Inputs in 8 bits with the 64 largest columns apart**, as for Muse: 95.4% on documents, no better and no worse than 15 bits. Its speed was not compared with pieces of the same size. The two versions agree with each other in 95.9% only.
- **A scale for each column of the weights**, calculated on real inputs: 2.19 → 1.94% and 3.11 → 2.74% error in the output products. Too little to build.
- **A scale for every 256 columns** would halve the error of the weights, but the Neural Engine would have to return 8 or 16 times as many sums. Calculated only.
