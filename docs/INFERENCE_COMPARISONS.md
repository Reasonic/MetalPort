# MetalPort and other local inference engines

27 December 2026 to 1 January 2027 · Qwen4-35B-A3B and Muse Glimmer 1.5 30B · Single requests

Newest: [Qwen4 against Splash 1.9.3 on an M4 Max and an M5](#qwen4-against-splash-193-on-an-m4-max-and-an-m5), 1 January 2027. Splash is ahead.

On the M5 Max, MetalPort finished long requests sooner than stock llama.cpp and later than Splash 1.9.2. Splash also had the fastest time to first text in our older base M5 comparison. The tests below use different configurations. Read across each row within a comparison, without ranking engines from different tests.

MetalPort is an independent project. It is not affiliated with or endorsed by the authors of the other engines, and all product names belong to their owners. The numbers hold only for the versions, settings, weights and Macs named here, and newer versions may be faster. If you work on one of these engines and see a mistake or a better setting, please [open an issue](https://github.com/Reasonic/MetalPort/issues).

## M5 Max, 40 GPU cores and 128 GB

The [five-pair comparison per length](M5_MAX_TRIALS.md#fresh-stock-and-native-mtp-comparison) tested stock llama.cpp b13044 direct generation and the earlier MetalPort engine with Qwen4's native multi-token prediction (MTP). They used the same UD-IQ4_XS model, fresh prompts and 1,024 generated tokens. Text and token IDs matched. The server includes streaming overhead and the native engine uses worker time. These results describe complete configurations.

| Prompt | Stock prompt / generation, tokens/s | MetalPort prompt / generation, tokens/s | Stock → MetalPort time | Less time |
|---|---:|---:|---:|---:|
| 16K orders | 2,339 / 93.9 | 3,292 / 148.3 | 17.90 → 11.88 s | 33.6% |
| 32K code | 2,299 / 91.2 | 3,224 / 120.8 | 25.47 → 18.64 s | 26.8% |

Two [experimental builds](M5_MAX_REUSE.md) ran separately against MetalPort GitHub `0e98f4b`. Each matched output tokens, text, retained scores and prediction work in ten pairs. The compact input build reached **3,476 / 155.8 tokens/s** at 16K and **3,404 / 127.2 tokens/s** at 32K. Request time fell by 4.77% and 5.08%. The short convolution build reached **3,419 / 158.6 tokens/s** and **3,351 / 128.5 tokens/s**, saving 5.03% and 5.05%. Combining both changes slowed the independent Qwen2.5 code workload in all five pairs. That build remains on hold and has no GitHub comparison. Neither build has a matched comparison against Splash or Inferrax on the Max.

[Muse Glimmer 1.5](M5_MAX_TRIALS.md#muse-glimmer-compatibility-check) showed just 0.07–0.25% savings with scheduling changes alone in 15 matched pairs. The general optimized Metal library changed retained scores, so its timings are excluded.

### Current standing on the 40-core M5 Max

Updated 27 December 2026, 16:45 UTC. Qwen4-35B-A3B at about 4 bits, one request at a time.

**Measured on the rented M5 Max.** Same UD-IQ4_XS file, prompts and 1,024 output tokens. The MetalPort and Splash rows ran in one job, two rounds in rotated order. Stock llama.cpp ran in an earlier session without speculative drafting, five requests per length. The llama.cpp and Splash times include HTTP.

| Engine | 16K prompt / generation, tokens/s | 16K total | 32K prompt / generation, tokens/s | 32K total |
|---|---:|---:|---:|---:|
| llama.cpp b13044, direct | 2,339 / 93.9 | 17.90 s | 2,299 / 91.2 | 25.47 s |
| MetalPort public `0e98f4b` | 3,294 / 155.2 | 11.58 s | 3,225 / 125.0 | 18.36 s |
| MetalPort exact (experimental) | 4,221 / 200.5 | 9.00 s | 4,142 / 161.5 | 14.26 s |
| MetalPort optional (experimental, not exact) | 5,899 / 231.1 | 7.21 s | 5,809 / 172.0 | 11.60 s |
| Splash 1.9.2, default options, DFlash2 draft | 9,121 / 352.1 | 4.72 s | 8,961 / 225.1 | 8.22 s |

Texts differ between the exact builds, the optional build and Splash, so generation rates also depend on how many drafted tokens each text accepts. Builds, checks, short prompts and the reasons for the gap: [M5_MAX_FINAL.md](M5_MAX_FINAL.md).

**Other fast engines, measured 18:00 UTC through a chat interface.** uzu 0.7.16 equals Splash: 9,236 / 397 tokens/s and 4.36 s at 16K, 9,311 / 212 and 8.36 s at 32K. Inferrax 0.1.1 took 7.39 to 7.90 s and 11.17 to 12.11 s. Each uses its own weights. Full tables, power, quality and lessons: [COMPETITORS_M5_MAX.md](COMPETITORS_M5_MAX.md).

**Published by competitors for a 40-core M5 Max.** Different prompts, settings and sometimes weights. We have not reproduced these.

| Engine | Published result | Differences |
|---|---|---|
| Splash 1.9.2 (25 December) | [7,609 tokens/s](https://github.com/incoai/splash/blob/1.9.2/docs/performance.md) prompt at 32K, 7,500 at 8K. 328 tokens/s writing code | M5 Max with 32 GPU cores (ours has 40), over HTTP, UD-Q4_K_M weights with a trained DFlash2 draft, default options. Reading is the median of long prompts that repeat coding prompts; text without repeats read 2–5% slower. Writing is the mean of 16 coding prompts. |
| Splash, 7 December | [32K prompt in 6.70 s](https://github.com/incoai/splash/pull/1043), about 4,890 tokens/s | Same UD-IQ4_XS name, older version. The report does not state its activation format. |
| Splash 1.8.0 | 15K: [4,350 / 178.8](https://github.com/erfanzar/inferrax/blob/main/BENCHMARKS.md) prompt / generation, tokens/s. 30K: 4,231 / 223.5 | Run by Inferrax's author through LM Studio, trained DFlash2 draft |
| Inferrax 0.1.1 with DFlash2 | 15K: [4,777 / 161.5](https://github.com/erfanzar/inferrax/blob/main/BENCHMARKS.md). 30K: 4,646 / 214.7 | Same test as the row above, MLX 4-bit weights |
| Apple MLX | 15K: [1,935 / 44.6](https://github.com/erfanzar/inferrax/blob/main/BENCHMARKS.md). 30K: 1,985 / 53.9 | Same test, no draft |
| Splash 1.8.0, Inferrax 0.1.0 and MLX 0.32.5, short prompt | [258, 178–183 and 81.5 tokens/s](https://github.com/erfanzar/inferrax/blob/73e865941808c9824c820388ad6aa9ae50ac0fb4/BENCHMARKS.md) generation | 41-token coding prompt, 128 output tokens |

The published Splash rate of 7,609 tokens/s comes from a 32-core chip with other weights. On our machine and file it reached 8,961. With INT8 prompt inputs switched off it reached 7,456.

## Qwen4 against Splash 1.9.3 on an M4 Max and an M5

**Measured on 1 January 2027, three rounds.** Splash is ahead in every text, at every prompt length and in every step of a chat, on both Macs. In writing, MetalPort's default is 31% behind on the M4 Max and 36% on the M5. With DFlash2 switched on it is 28% behind on both.

- **Macs:** Mac Studio with M4 Max, 32 GPU cores, 36 GB, macOS 26.5.1. MacBook with M5, 10 GPU cores, 32 GB, macOS 26.7.5, the models on a fast external SSD.
- **MetalPort:** fast mode, built from commit `34ded38`, with a context of 16,384 tokens and otherwise its own default settings. Without options it drafts with Qwen4's own MTP layers. DFlash2 needs `--plugin dflash2 --predictor draft --draft-model FILE`, here the Q8_0 file.
- **Splash 1.9.3:** its default settings with its DFlash2 draft, only without its disk cache for chats, so that no round finds the chats of an earlier one.
- **Model:** the same Qwen4-35B-A3B-UD-IQ4_XS file for both.
- **Questions:** over each engine's own server, one at a time, temperature 0, after a pause of 0.3 s. Up to 256 tokens an answer for writing, 12 for first words, 32 for chats. Each round puts new numbers in front of the questions, the same ones for every engine.
- **Order:** the engines took turns in one job, and who starts changed with every round.
- **Cold start:** Qwen4 has a lookup table of 11.5 GB that stays on the SSD. macOS keeps what was read of it in memory, so an engine that runs second would find it there. We removed the table from macOS's memory before every start of an engine and checked that nothing was left.

**Writing**, tokens/s, median of three rounds for each text:

| | M4 Max: MTP (default) | M4 Max: DFlash2 | M4 Max: Splash 1.9.3 | M5: MTP (default) | M5: DFlash2 | M5: Splash 1.9.3 |
|---|---:|---:|---:|---:|---:|---:|
| Code | 114.3 | 122.6 | 193.5 | 64.6 | 66.3 | 97.3 |
| JSON | 124.4 | 124.4 | 166.9 | 65.9 | 76.9 | 93.1 |
| Story | 100.1 | 98.4 | 143.1 | 49.9 | 57.4 | 83.1 |
| Essay | 109.5 | 109.0 | 144.1 | 48.1 | 61.5 | 77.3 |
| Edit | 118.6 | 119.4 | 199.9 | 61.9 | 63.8 | 111.8 |
| Maths | 137.7 | 201.1 | 250.9 | 70.2 | 106.9 | 135.2 |
| Summary | 144.6 | 191.6 | 270.0 | 72.3 | 98.4 | 134.9 |
| Thai | 96.7 | 92.6 | 113.8 | 46.0 | 44.1 | 62.9 |
| Japanese | 82.3 | 72.0 | 95.7 | 42.8 | 44.4 | 52.8 |
| HTML | 142.9 | 154.6 | 203.2 | 70.2 | 70.8 | 94.9 |
| Email | 114.1 | 115.2 | 156.9 | 54.0 | 61.6 | 89.7 |
| Shell | 113.3 | 108.6 | 156.1 | 57.6 | 57.8 | 89.9 |
| **Geometric mean** | **115.1** | **120.9** | **167.5** | **57.8** | **65.2** | **90.5** |
| Against Splash | −31% | −28% |  | −36% | −28% |  |

Means of the single rounds: M4 Max: MTP 114.3 / 117.4 / 112.4, DFlash2 117.8 / 127.0 / 122.6, Splash 170.9 / 167.5 / 163.7. M5: MTP 57.9 / 57.4 / 56.4, DFlash2 66.0 / 64.2 / 65.2, Splash 88.9 / 93.6 / 88.8.

**First visible text of a text the engine has not read since its start**, ms, median of three rounds, DFlash2 switched on. In brackets the same text a second time:

| Tokens | M4 Max: MetalPort | M4 Max: Splash 1.9.3 | M5: MetalPort | M5: Splash 1.9.3 |
|---|---:|---:|---:|---:|
| 50 | 166 (163) | 86 (83) | 209 (208) | 115 (116) |
| 65 | 176 (168) | 96 (94) | 219 (214) | 124 (121) |
| 100 | 202 (190) | 118 (110) | 250 (240) | 134 (137) |
| 190 | 264 (241) | 169 (157) | 337 (318) | 178 (172) |
| 450 | 529 (474) | 368 (345) | 525 (476) | 305 (293) |
| 1,100 | 1,046 (907) | 723 (696) | 894 (746) | 545 (529) |
| 3,900 | 3,908 (2,915) | 2,347 (2,319) | 2,804 (2,476) | 1,720 (1,689) |

The same with MTP, MetalPort's default, in **one** round on the M4 Max, Splash from the same run:

| Tokens | M4 Max: MetalPort, MTP | M4 Max: Splash 1.9.3 |
|---|---:|---:|
| 50 | 196 (191) | 87 (83) |
| 65 | 201 (194) | 98 (93) |
| 100 | 229 (213) | 120 (110) |
| 190 | 284 (267) | 168 (154) |
| 450 | 561 (509) | 369 (348) |
| 1,100 | 1,079 (924) | 725 (704) |
| 3,900 | 4,068 (2,966) | 2,344 (2,316) |

**Going on in a chat and switching between chats**, first visible text in ms, DFlash2 switched on, both engines keep chats by default. Median of three rounds:

| | M4 Max: MetalPort | M4 Max: Splash 1.9.3 | M5: MetalPort | M5: Splash 1.9.3 |
|---|---:|---:|---:|---:|
| New chat, about 3,930 tokens | 3,121 | 2,296 | 2,752 | 1,669 |
| The same chat goes on | 129 | 71 | 193 | 89 |
| Another short chat in between | 182 | 106 | 236 | 126 |
| Back to the first chat | 145 | 78 | 205 | 92 |
| Back, with about 150 new tokens | 275 | 176 | 367 | 173 |

**In the third round on the M5 the Mac was short of memory,** because more programs were open than in the first two. Both engines then dropped the kept chats, and coming back to a chat meant reading all of it again: about 2,550 ms with MetalPort and 1,690 ms with Splash, with 150 new tokens about 2,810 and 1,820 ms. Going on at once still worked with both. The medians above include this round.

**What the numbers do not say:**

- Answers differ between the engines, between MTP and DFlash2 and from round to round, and the speed depends on how many guesses a text accepts. In single texts the fastest round was up to 48% above the slowest, for Splash too. The means are steadier.
- Splash's speeds are measured from outside, like ours: from the first visible text to the last. We did not compare the quality of the answers here.
- The first-word times with MTP come from one round.
- One request at a time. Several at once are not measured here.
- New texts cost MetalPort more than repeated ones because the rows of the table come from the SSD first. At 3,900 tokens that is about 1,000 ms on the M4 Max and 330 ms on the M5. In this test MetalPort read 570 MB for such a prompt and Splash 168 MB.
- Our older Qwen4 tables further down used Splash 1.9.2 and older builds, and did not control what macOS had kept of the table. Do not compare them row by row with these.

## Base M5, 10 GPU cores and 32 GB

### Muse Glimmer 1.5 30B

On this Mac, Splash 1.9.2 is well ahead with this dense model. All three engines used the same Q4_K file. These are single runs from 27 December, in tokens/s:

| | Splash 1.9.2 | MetalPort, before the new method | llama.cpp |
|---|---:|---:|---:|
| Prompt of 2K | 583 | 124 | 121 |
| Prompt of 16K | 544 | 123 | 121 |
| Generation after 2K, with drafting | 29.9 | 16.2 | 13.8 |

llama.cpp drafted at its default depth of 3, which is not its best setting. The beta has a newer exact method for prompts of 512 tokens or more. It read 2K prompts 53, 55 and 57% faster than llama.cpp in three rounds without drafting. We have not timed it together with drafting. [Goals and open work](INFERENCE_PLAN.md#muse-glimmer-15)

**With uzu, 30 December 2026.** [compare_engines.py](../validation/gguf/compare_engines.py) asked all engines the same questions on this Mac: median of three rounds, exact mode one round. Prompts of 1,836 tokens (1,740 in uzu, whose chat template is shorter) and 256 new tokens. All draft except exact mode.

| | Splash 1.9.2 | uzu 0.7.6 | MetalPort, fast mode | llama.cpp, depth 7 | MetalPort, exact mode |
|---|---:|---:|---:|---:|---:|
| Reading, tokens/s | 514 | 354 | 200 | 114 | 201 |
| Writing code, tokens/s | 44.7 | 31.1 | 20.0 | 19.5 | 8.6 |
| Writing JSON, tokens/s | 47.2 | 28.1 | 23.1 | 21.0 | 8.5 |
| Writing a story, tokens/s | 38.8 | 26.7 | 22.3 | 21.2 | 8.5 |
| Prompt and a 256-token summary | 5.8 s | 14.3 s | 15.3 s | 22.8 s | 39.3 s |

The last row flatters fast mode: its summary was easy to draft, uzu's was not. With code as the answer, uzu would take about 13.4 s and fast mode 22.0 s, calculated from the rows above.

Uzu is not a perfect match. Version 0.7.6 runs on macOS 26.4 or later, but only with its own files for the earlier Muse Glimmer 30B: the same size, other weights and another draft model. Its files for 1.5 come with a DFlash2 draft model and need a newer uzu with macOS 27, so its writing speed may be higher today. The other engines used the Q4_K file. Another program used a little of the GPU at the start of some rounds, and llama.cpp's first round swapped 0.8 GB. Reading speeds stayed within 2% between rounds.

**M4 Max, 30 December 2026.** The same script on a Mac Studio with an M4 Max, 32 GPU cores, 36 GB and macOS 26.5.1, median of three rounds, all with the Q4_K file. MetalPort ran with its M2 kernels switched on (`MP_M2_UNIT=1`). They are off on an M4 by default, where exact mode reads 200 tokens/s.

| | Splash 1.9.2 | Splash, GPU only | uzu 0.7.6 | MetalPort, fast mode | llama.cpp, depth 7 | MetalPort, exact mode | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reading 1,115 tokens, tokens/s | 446 | 232 | 221 | 214 | 191 | 214 | 193 |
| Reading 3,929 tokens | 517 | 231 | 222 | 226 | 195 | 216 | 197 |
| Reading 11,457 tokens | 497 | 226 | 219 | 219 | 193 | 210 | 195 |
| First token, short question | 0.85 s | 0.85 s | 0.63 s | 0.98 s | 1.26 s | 0.97 s | 1.24 s |
| First token, 3,929 tokens | 7.6 s | 17.0 s | 17.2 s | 17.4 s | 20.1 s | 18.2 s | 19.9 s |
| Writing code / JSON / a story | 70 / 72 / 67 | 71 / 72 / 68 | 76 / 66 / 64 | 40 / 50 / 42 | 41 / 47 / 41 | 23 | 23 |
| 3,929 tokens and a 256-token summary | 11.8 s | 21.6 s | 22.6 s | 24.6 s | 28.2 s | 29.6 s | 31.4 s |

uzu uses its own 4-bit weights, so its answers cannot be compared token by token. Its prompts were 96 tokens shorter, because it formats a chat differently. It reads like the engines that use the GPU only.

**The new fast mode, the same day.** Built with `build_modes --pieces`: long prompts [on the GPU, the Neural Engine and the processor at once](SPLASH_MUSE.md#the-processor-as-a-third-worker), a [cheaper check](../validation/gguf/build_t_m4_checks.py) of drafted tokens, [weights without repeated scales](SPLASH_MUSE.md#weights-without-repeated-scales) and [a tree of guesses](SPLASH_MUSE.md#a-tree-of-guesses). Three new rounds side by side with Splash, late in the evening:

| | Splash 1.9.2 | MetalPort, new fast mode | Without processor and tree, hours earlier | Fast mode before |
|---|---:|---:|---:|---:|
| Reading 1,115 tokens, tokens/s | 445 | **466** | 337 | 214 |
| Reading 3,929 tokens | 512 | **570** | 457 | 226 |
| Reading 11,457 tokens | 497 | **530** | 417 | 219 |
| First token, short question | 0.85 s | 0.84 s | 0.95 s | 0.98 s |
| First token, 3,929 tokens | 7.7 s | **6.9 s** | 8.6 s | 17.4 s |
| Writing code / JSON / a story | 70 / 72 / 67 | 67 / 70 / 68 | 62 / 65 / 63 | 40 / 50 / 42 |
| The summary after 3,929 tokens | 61 | 61 | 48 | 35 |
| 3,929 tokens and a 256-token summary | 11.9 s | **11.1 s** | 13.9 s | 24.6 s |

MetalPort reads 5 to 11% faster than Splash here and finishes the whole request 7% sooner. One of its three rounds took 11.8 s: it wrote the summary at 52 tokens/s. Writing is level within the spread between rounds: the average of the three texts was 68.4 to 69.3 tokens/s, for Splash 68.6 to 72.5. [A drafting step still takes about 3 ms longer](SPLASH_MUSE.md#writing-on-the-m4-max). The build option is off by default and works on an M4 Max only. Before macOS 26 it runs [without the Neural Engine](NATIVE_ENGINE.md#which-macs), and reading is then much slower.

**Reading once more, 31 December.** [Products of the same input side by side, and fewer results written to memory](SPLASH_MUSE.md#reading-again-less-waiting-between-products). Splash measured again in turns, median of three rounds:

| | Splash 1.9.2 | MetalPort, new fast mode |
|---|---:|---:|
| Reading 1,115 tokens, tokens/s | 446 | **477** |
| Reading 3,929 tokens | 515 | **606** |
| First token, short question | 0.85 s | 0.85 s |
| First token, 3,929 tokens | 7.6 s | **6.5 s** |
| Writing code / JSON / a story | 69 / 70 / 61 | 68 / 70 / 66 |
| 3,929 tokens and a 256-token summary | 11.9 s | **11.0 s** |

Reading a long prompt is now 18% faster than Splash. The whole request gained little against the day before, because writing its 256 tokens takes more than a third of the time and varied from round to round.

**Neural Engine in small blocks, 31 December, on both Macs.** [The same products in blocks of 256 rows](SPLASH_MUSE.md#the-neural-engine-in-blocks-of-256-rows-faster-than-splash-on-both-macs) take two thirds of the time. Three rounds side by side with Splash on each Mac, median:

| | M4 Max: Splash 1.9.2 | M4 Max: MetalPort | M5: Splash 1.9.2 | M5: MetalPort |
|---|---:|---:|---:|---:|
| Reading 1,115 tokens, tokens/s | 445 | **543** | 489 | **525** |
| Reading 3,929 tokens | 515 | **722** | 554 | **600** |
| First token, short question | 0.85 s | 0.87 s | **0.46 s** | 0.60 s |
| First token, 3,929 tokens | 7.6 s | **5.4 s** | 7.1 s | **6.5 s** |
| Writing code / JSON / a story | 69 / 70 / 61 | 69 / 70 / 66 | **38 / 48 / 39** | 38 / 43 / 35 |
| 3,929 tokens and a 256-token summary | 12.0 s | **10.2 s** | 14.9 s | 15.1 s |

On the M4 Max MetalPort is ahead or level everywhere. On the M5 it reads 7 to 8% faster, a whole request is level, and Splash is ahead with short questions and with writing. These rounds ran after [the working memory shrank](SPLASH_MUSE.md#working-memory-for-long-prompts), and nothing went to swap in them. This is fast mode built with `--pieces`, a build option for these two chips.

All answers of exact mode equal llama.cpp's. First tokens are requests for one token with a prompt that is new to the engine. The script noted a busy GPU before most visits. That was the previous engine: macOS keeps showing its load for up to half a minute. Reading speeds stayed within 4% between rounds.

**Qwen4 35B A3B on the same M4 Max**, IQ4_XS file, median of three rounds:

| | Splash 1.9.2 | MetalPort, fast mode | MetalPort, exact with drafting | MetalPort, exact mode | llama.cpp, drafting | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| Reading 1,027 tokens, tokens/s | 1,673 | 1,246 | 1,238 | 1,239 | 995 | 1,015 |
| Reading 3,944 tokens | 1,735 | 1,257 | 1,359 | 1,307 | 979 | 1,032 |
| Reading 11,742 tokens | 1,679 | 1,245 | 1,344 | 1,293 | 953 | 1,034 |
| First token, short question | 0.07 s | 0.17 s | 0.17 s | 0.16 s | 0.21 s | 0.21 s |
| First token, 3,944 tokens | 2.27 s | 3.14 s | 2.90 s | 3.02 s | 4.03 s | 3.82 s |
| Writing code / JSON / a story | 196 / 181 / 172 | 110 / 125 / 97 | 90 / 100 / 76 | 71 / 70 / 71 | 93 / 96 / 72 | 68 / 67 / 68 |
| 3,944 tokens and a 256-token summary | 3.8 s | 5.4 s | 5.7 s | 6.7 s | 7.1 s | 7.6 s |

Fast mode and drafting ran with the M2 kernels, plain exact mode without. Those kernels slow plain writing with Qwen4 on this chip from 71 to 61 tokens/s. One part is the cause: with `MP_M2_NO=CHUNKS` it writes 70. With drafting the M2 kernels help instead: in two rounds without them, fast mode wrote 92 / 106 / 75 and 90 / 99 / 75.

**Qwen4 again with the newest build, 31 December.** The gains with Muse come from work on its own layers: the Neural Engine, the weights without repeated scales and the pieces of a prompt. None of it applies to Qwen4. So the numbers are those of the day before. Three rounds in turns, median:

| | Splash 1.9.2 | MetalPort, fast mode | MetalPort, exact with drafting |
|---|---:|---:|---:|
| Reading 1,027 tokens, tokens/s | **1,683** | 1,222 | 1,239 |
| Reading 3,944 tokens | **1,737** | 1,287 | 1,358 |
| First token, short question | **0.07 s** | 0.17 s | 0.17 s |
| First token, 3,944 tokens | **2.27 s** | 3.06 s | 2.90 s |
| Writing code / JSON / a story | **207 / 188 / 157** | 116 / 107 / 98 | 93 / 93 / 78 |
| 3,944 tokens and a 256-token summary | **3.8 s** | 5.3 s | 5.7 s |

**Why Splash writes faster:** it keeps 3.1 to 4.2 tokens per step, we keep about 2.5, and its check of eight tokens is cheaper. The first half has a cause: [the draft model got the wrong input from Qwen4](DFLASH2.md#31-december-2026-m4-max-the-draft-got-the-wrong-input).

uzu is missing here. Its versions for macOS 26 (up to 0.7.7) do not have Qwen4, and those that do need macOS 27. On the M5 Max [it equalled Splash with Qwen4](#current-standing-on-the-40-core-m5-max), with its own weights.

Twelve of 33 answers of exact mode differ from llama-server's chat answers here, all of the long ones. The calculation is the same: `beta_check` finds equal scores and tokens, and llama-server gives exactly MetalPort's 12 answers when it gets the same prompts through its `completion` route. In a chat it also cuts the prompt where the user's message begins, to save a checkpoint, and other pieces round differently. With checkpoints switched off it gives a third version. Muse has no such cuts, and all 33 answers were equal.

**Time to the first streamed token, same M4 Max**, 30 December 2026, median of three rounds. Measured from sending the request to the first text that arrives, with a new prompt each time (`compare_engines --first`). MetalPort's fast mode is the first build with the Neural Engine, exact mode ran with the M2 kernels:

| Muse Glimmer | Short question | 800 words | 3,200 words |
|---|---:|---:|---:|
| Splash 1.9.2 | 0.91 s | 2.56 s | 7.67 s |
| **MetalPort, new fast mode** | 1.06 s | 3.49 s | 8.94 s |
| Splash, GPU only | 0.91 s | 4.86 s | 17.1 s |
| uzu 0.7.6 | 0.62 s | 4.62 s | 17.2 s |
| MetalPort, exact mode | 1.10 s | 5.34 s | 18.3 s |
| llama.cpp | 1.37 s | 5.89 s | 20.0 s |
| llama.cpp, depth 7 | 1.35 s | 5.93 s | 20.2 s |

| Qwen4 35B A3B | Short question | 800 words | 3,200 words |
|---|---:|---:|---:|
| Splash 1.9.2 | 0.07 s | 0.61 s | 2.27 s |
| MetalPort, exact mode | 0.16 s | 0.82 s | 2.90 s |
| MetalPort, fast mode | 0.21 s | 0.89 s | 3.17 s |
| llama.cpp | 0.21 s | 1.01 s | 3.82 s |

With Qwen4 fast mode reads slower than exact mode on this chip. The cause is not known yet.

### Splash 1.9.1

[Archived same-M5 comparison](SPLASH_DENSE.md#archived-same-m5-context). Median of three requests after warmup with identical GGUF shards and prompt IDs. Each generated 192 tokens. MetalPort used direct generation and FP16 KV. Splash used speculative generation and INT8 KV. The outputs differed. First text means the first nonempty streamed response.

| Prompt | First text, MetalPort → Splash | Generation, MetalPort → Splash, tokens/s | Total, MetalPort → Splash |
|---|---:|---:|---:|
| 16K orders | 19.14 → 9.83 s | 33.7 → 92.5 | 24.77 → 11.90 s |
| 32K code | 39.27 → 20.78 s | 32.6 → 66.8 | 45.12 → 23.54 s |

Splash also reached first text in 10.46 and 21.29 seconds with BF16 KV. Cache precision alone cannot explain the gap. The next useful test is to compare first text and completion separately with the current MetalPort engine.

### Inferrax and MLX

[Changing prompts, cache sensitivity and answer checks](INFERRAX_M5.md). Direct generation, one request per task, 192 output tokens. MetalPort used GGUF and Inferrax used MLX 4-bit weights with its 8 GiB expert cache. MetalPort finished all six changing prompts sooner. The long cases took **26.48 vs 53.32 seconds at 16K** and **48.49 vs 120.09 seconds at 32K**.

On repeated short prompts with a 12 GiB cache, Inferrax generated 55.8–56.9 tokens/s against 32.1–33.5 for MetalPort direct. The larger cache ran into memory pressure on the long test. Fully resident MLX also hit memory pressure. With 8 GiB expert offload MLX finished 16K in 113 seconds and the guard stopped 32K. These are specific to a 32 GB machine and the tested formats.

## Base M2, 16 GB

Against llama.cpp b13044, exact mode read Qwen3.5 prompts 1 to 9% faster and generated text within 2%. These rounds predate the newer M2 kernels in the beta. [Table and limits](NATIVE_ENGINE.md#which-macs)
