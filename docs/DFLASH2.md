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

### 31 December 2026: a new depth rule and a cheaper draft

**DFlash2 is now our fastest way to draft for Qwen4 on the M4 Max.** Median tokens/s in fast mode, 256 tokens per text, the ways in turns, two rounds. Code, JSON and the story were used for tuning, the other five were not.

| Way | All eight | Code | JSON | Story | Shell | Essay | Recipe | HTML | Email |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No draft | 58.6 | | | | | | | | |
| The model's own predictor (MTP), 3 guesses, the default | 106.0 | 104 | 122 | 102 | 120 | 93 | 101 | **124** | 93 |
| DFlash2, always 3 guesses | 110.7 | 114 | 117 | **109** | 125 | **105** | 104 | 111 | 104 |
| **DFlash2, the engine chooses** | **113.8** | **119** | **128** | 106 | **129** | 103 | **109** | 114 | **108** |

**Drafting in fast mode can change a Qwen4 answer, not only the last digits of its scores. Exact mode does not.** A check of several rows rounds differently from one row, and such a tiny difference can change which experts are chosen where two are almost tied, which moves the scores by tenths. Example, a shell question on the M4 Max: plain generation writes token 271 at place 195 of the answer, drafting in fast mode writes 198, with DFlash2 and with Qwen4's own predictor alike. Unchanged llama.cpp b13044 switches between the same two when it reads the same tokens in other groups (48 prompt tokens, then the answer):

| Prompt read as | Then rows at a time | Lead of 271 over 198 |
|---|---:|---:|
| 44 + 4, as in our worker | 1 | +0.089 |
| 44 + 4 | 2 | -0.188 |
| 44 + 4 | 4 or 8 | +0.090 |
| in one piece | 1 | -0.198 |

We saw a switch of experts directly for the prompt in one piece (position 45, layer 19, where the last chosen expert leads by 0.002 or less). We have not yet repeated the exact checks of the drafted answer. In fast mode with always 8 rows, 7 of 8 answers of 200 tokens equal plain generation. In exact mode with always 8 rows all did: eight of 160 tokens, three mixed ones of 500, and this one of 200.

**Memory:** Qwen4 needs less with DFlash2 than with its own predictor, probably because the predictor's layers then stay unloaded: 21.7 against 23.3 GB at the peak with a context of 4,096, and 21.7 against 23.9 GB with 16,384 (M4 Max, 2,880 tokens read, 300 written, one run).

Later changes of the same day are measured one by one, each against the version without it, in turns:

| Change | Before | After | Test |
|---|---:|---:|---|
| Depth rule: a row's price is what this draft reaches at its best depth. It was the speed without drafting, so rows were checked that did not pay | 108.9 | 114.4 | 8 texts, 3 rounds, faster on all eight |
| [The 16 best tokens](../validation/gguf/build_t_draft_top.py) in two readings of the scores, not six | 4.17 ms per draft pass | 4.04 ms | 8 texts, 2 rounds, always 8 rows |
| [First part of the vocabulary](../validation/gguf/build_t_draft_words.py): the draft scores 98,304 of 248,320 tokens while the text stays there | 111.8 | 115.1 | 11 texts, 3 rounds |

- **The times follow the requests.** They are measured at load and corrected between two requests, never within one. `MP_DRAFT_COSTS` fixes them.
- **The first part of the vocabulary** holds nearly every token of our English, German and code texts: 0.4% of the tokens lie above. Four such tokens within 192 bring back the whole matrix. Thai and Chinese lost nothing (92 and 108 tokens/s both ways), Japanese gained 2%. In three answers of 500 tokens that change the language (English, Thai, English; Python with Thai comments, then English; English, Japanese, English) the steps were 359 against 358 and the speed 146.2 against 142.7 tokens/s (one run). The code with Thai comments went back to the whole matrix at token 20 and left it again at token 337; the other two never needed it. It can only change guesses, because the target scores the whole vocabulary. `MP_DRAFT_WORDS=0` turns it off. Muse does not use it: there 2 to 5% of the tokens of English and code lie above.
- **Where the draft pass spends its time** (one command buffer per operation, so the sum is too high): the output matrix 1.5 ms, the five feed-forward parts 0.7, attention 0.5, the best tokens 0.3, taking in the features 0.2, and about 1 ms in many small operations.

### 31 December 2026: why Splash keeps more tokens, and no tree for Qwen4

**Splash checks a tree of guesses ([its own notes](SPLASH_M5_MAX.md)), we check a chain.** By our simulation that explains most of the difference in kept tokens. We recorded the draft's candidates at every position of eight answers and replayed them (simulated, no GPU):

| Rows with guesses | Steps for 255 tokens: code / JSON / a story | All eight texts |
|---|---:|---:|
| Chain of 3 | 96 / 94 / 109 | 775 |
| Chain of 7 | 77 / 74 / 96 | 636 |
| Tree of 7 | 73 / 68 / 87 | 585 |
| Tree of 15 | 68 / 60 / 78 | 522 |
| Splash 1.9.3, from its own log | 69 / 71 / 83 | about 580 |

**The tree accounts for all of it.** We also replayed the texts that Splash 1.9.3 itself wrote for code, JSON and the story. A tree of 7 needs 226 steps there, Splash about 222, our chain 242.

**We found no fault in the draft itself.** A second version, written with numpy from the published weights, needs the same steps as the engine: 77 / 74 / 96 non-causal, 81 / 77 / 95 causal. Moving the positions by one makes it worse. Other things that did not matter, in steps on the eight texts: 8 bits 640, 16 bits 643, non-causal 636, exact mode 648. Three other signals from the target were worse than the current 640: after the final head mixer 820, the attention's gate on the raw streams 737, the mixer's gate on them 889.

**We did not build the tree.** It would have to gain 8%, and it does not at any price of a check that we expect (calculated from the recorded guesses, both sides with their best setting, eight texts):

| Price of a check | Chain, tokens/s | Tree, branching free | Tree, branching 0.8 ms | Tree, branching 1.5 ms |
|---|---:|---:|---:|---:|
| Today: 8 rows 25.6 ms, 16 rows 55 ms | 120.6 | +1.5% | -1.5% | -4.0% |
| 8 rows 22 ms | 129.6 | +2.0% | -1.3% | -3.8% |
| Hoped for: 8 rows 18.5 ms, 16 rows 30 ms | 141.4 | +5.5% | +2.0% | -0.6% |
| Splash's steps: 18.9 ms with 8 rows, 24.9 with 16 | 176.5 | +6.2% | +1.9% | -1.6% |

**A second choice only at the weakest place does not pay either.** Calculated again with the newer times of a check in fast mode (1 to 8 rows: 17.2, 15.6, 17.8, 19.2, 20.8, 22.5, 24.7, 26.3 ms, plus 3.3 ms for the draft and the rest), at most 8 rows, eight texts:

| Guesses | Tokens per step | Tokens/s, branching free | Branching 0.8 ms |
|---|---:|---:|---:|
| Chain, depth by our rule | 3.14 | 126.9 | |
| Chain and one second choice with what follows it | 3.31 | +1.0% | +0.1% |
| Tree, up to 4 choices per place | 3.33 | +1.4% | +0.2% |

- A tree saves steps, but it fills every check. The chain checks few rows where the draft is unsure, and that saves nearly as much time.
- Up to 15 guesses were never better than up to 7 here.
- The price of branching is assumed. Every linear attention layer would have to keep one state per branch, and its convolutions and the pooled attention cache would have to follow the branches. Even at no price the gain stays below 8%.
- Muse is different: its checks cost the same at any size up to eight rows, so its tree pays.

### 31 December 2026: no new plan of the memory for each question

The DFlash2 plugin told llama.cpp at every question which layers it wants to see, also when nothing changed, and llama.cpp then planned the memory of its graphs again. Now only a change does that. `MP_PLAN_AGAIN=1` is the old way, and the statistics count the plans (`graph_plans`). First visible text at about 50 tokens, Qwen4, medians of 8 questions per run, two pairs of runs:

| Mac | Saved in pair one | Pair two |
|---|---:|---:|
| M4 Max | 27.5 ms | 20.5 ms |
| M5 | 24.5 ms | **18.9 ms** |

The rule written down before was at least 20 ms in both pairs. **The M5 misses it by 1.1 ms in one of two pairs.** We took the change in anyway, because it changes no calculation, the plans fall from one per question to zero, and no answer differed in 24 questions on each Mac. The log had suggested 42 to 45 ms, about twice of what was measured.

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
