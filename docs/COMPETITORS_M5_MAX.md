# uzu, Inferrax and Splash on the M5 Max

27 December 2026, 17:52 to 18:10 UTC · M5 Max, 40 GPU cores, 128 GB · Qwen4-35B-A3B at about 4 bits · one request at a time

Two engines match each other and lead everything else we measured: **Splash 1.9.2 and uzu 0.7.16**. Uzu gets there with a different weight format, a much smaller draft model and less power. Inferrax 0.1.1 reads prompts at about half their speed.

For these measurements we ran the released programs as black boxes and read their public pages and model files. Inferrax was built from its release source because it has no binary. Separately, earlier reviews read parts of the public source of [Splash 1.9.1](SPLASH_DENSE.md) (Apache-2.0) and [Inferrax](INFERRAX_DENSE.md) (MIT). No code of these projects was imported into MetalPort.

## Speed

All three through the same chat client, streaming, greedy, prompt cache off. Same prompts and token counts, but **each engine uses its own weights and writes its own text**. Uzu and Splash: two runs in rotated order (175738, 180114, 180228). Inferrax: one run (175840).

| Engine | Prompt 16K / 32K, tokens/s | Generation 16K / 32K, tokens/s | Total 16K / 32K | 12 everyday prompts, generation | All 12 requests |
|---|---:|---:|---:|---:|---:|
| uzu 0.7.16, Mirai-M weights | 9,236 / 9,311 | 397 / 212 | 4.36 / 8.36 s | 237 | 33.0 s |
| Splash 1.9.2, UD-IQ4_XS | 8,936 / 8,773 | 327 / 220 | 4.97 / 8.40 s | 240 | 32.8 s |
| Inferrax 0.1.1, MLX 4-bit, INT8 KV | 4,862 / 4,805 | 255 / 235 | 7.39 / 11.17 s | 209 | 42.6 s |
| Inferrax 0.1.1, MLX 4-bit, FP16 KV | 4,917 / 4,670 | 224 / 201 | 7.90 / 12.11 s | 216 | 42.5 s |

16K and 32K generate 1,024 tokens, the everyday prompts 512 each. Generation is all tokens divided by all generation time. Splash's 32.8 s is its second run. In the first run a warm-up shared text with one prompt, so its first token there came too early.

MetalPort was not in these jobs. Its latest results on the same prompts, sent as token IDs (163859, 151248):

| MetalPort | Prompt 16K / 32K | Generation 16K / 32K | Total 16K / 32K | 12 prompts, generation | All 12 |
|---|---:|---:|---:|---:|---:|
| Optional, `fastTileChain` | 5,899 / 5,809 | 231 / 172 | 7.21 / 11.60 s | 174 | 47.7 s |
| Exact, `exactAllRelease` | 4,221 / 4,142 | 201 / 162 | 9.00 / 14.26 s | 162 (earlier exact build) | 55.7 s |

## Time to first token by prompt length, ms

One request per length (180848).

| Tokens | 29 | 125 | 253 | 509 | 1,021 | 2,045 | 4,093 | 8,188 | 65,533 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Splash | 28 | 56 | 72 | 99 | 149 | 260 | 478 | 918 | 7,472 |
| uzu | 396* | 575* | 59 | 84 | 155 | 271 | 499 | 925 | 7,012 |
| Inferrax | 73 | 95 | 129 | 170 | 260 | 447 | 879 | 1,729 | 14,524 |

\* The first requests after uzu starts are slow. Later 50-token prompts took 36 to 38 ms.

## Power

| | Watts reading / generating | Energy to read 16K |
|---|---:|---:|
| uzu | 83 / 44 | 147 J |
| Splash | 106 / 50 | 194 J |
| Inferrax | 84 / 57 | 280 J |
| MetalPort `fastTileChain` (earlier job) | 66 / – | 186 J |

GPU energy counter only. Uzu reads as fast as Splash with 24% less GPU energy, so it does less work or moves less data per token. We do not know which part saves it.

## Generation per pass

Uzu's own log for the 12 prompts: 2,130 passes, 2.88 tokens per pass, 12.2 ms per pass (calculated from 180114). Splash took 13.3 ms and 3.68 tokens per cycle in an earlier job (151248), MetalPort 15.0 ms and 2.61. Counting rules may differ between engines.

## Answer quality

The first 59 of our 144 questions, same prompt lengths and scoring. Uzu ran through chat (180414).

| | Fully right, of 59 | Recall questions fully right, of 10 | All others, of 49 |
|---|---:|---:|---:|
| uzu, Mirai-M | 46 | 10 | 36 |
| Splash, UD-IQ4_XS | 41 | 2 | 39 |
| MetalPort `exactStack`, UD-IQ4_XS | 40 | 3 | 37 |
| MetalPort `fastTileChain`, UD-IQ4_XS | 40 | 1 | 39 |

Uzu's whole lead is recall from long text: 100 of 100 facts against 91 to 93. All three engines on UD-IQ4_XS miss there, so **the weight file is the likely cause**, not the engine. That is ten questions, so it needs a repeat. Uzu's speed did not cost visible quality in this small test. The remaining 85 questions were not run: the rental's measurement deadline had passed.

## What we can learn

| # | Observation | What it suggests for MetalPort | Status |
|---|---|---|---|
| 1 | Uzu's model card states plain 4-bit integers in groups of 64, BF16 scales, some 8-bit layers, and random Hadamard rotations against outliers. IQ4_XS needs a table lookup for every weight. | Support a plain-integer 4-bit format next to GGUF. On our chip map INT8 × INT4 reaches 62 T products/s, and IQ4_XS layers read at 417 GB/s against 545 for Q8_0. | Not tested in our engine |
| 2 | Inferrax also uses plain 4-bit weights and reads at half the speed. | The format alone is not enough. Kernels and small-operation overhead matter as much. | Measured |
| 3 | Uzu's draft model is 116 MB, against about 800 MB for DFlash2. Its settings allow 8 drafted positions in a tree. | A small draft and a cheap pass can equal a large draft with more accepted tokens. Making our pass cheaper comes before a larger draft. | Measured, cause inferred |
| 4 | Uzu's card keeps routers in BF16, and its recall was perfect here. | Test recall with Q4_K_M, or with IQ4_XS and higher-precision routers. This is a quality gain that costs little speed. | Hypothesis |
| 5 | INT8 KV changed Inferrax's generation by +14 and +17% at 16K and 32K, and by −3% on everyday prompts. | Worth one test at long context only. Texts differ, so part of this is drafting luck. | One run |
| 6 | Prompt speed of uzu and Splash stays level to 65K tokens. | Nothing in the model forces a slowdown at length. | Measured |

Rows 1 and 4 are new directions. The others support the order already in [M5_MAX_FINAL.md](M5_MAX_FINAL.md#next-steps-by-expected-gain).

## Limits

One machine and one model. Weight files differ, so this compares complete products, not engines alone. Uzu's published 8,871 and 267 tokens/s ([vendor page](https://trymirai.com/inference-runtime)) used other prompts. We saw 6,600 to 9,300 for prompts from 1K up and 237 on average. MLX, oMLX and MLX Serve were not run.

## To repeat on another Mac

- uzu: `mirai-aarch64-apple-darwin` 0.7.16 with `trymirai/Qwen4-35B-A3B-M`, revision `4d3b9b022d`. Newer revisions do not load in 0.7.16. Give the model by name, not by folder. It stores 31 GB in `~/.cache/mirai` even when `HOME` points elsewhere.
- Inferrax: release 0.1.1 source, MLX 4-bit weights and tokenizer files in one folder.
- Client: `.cache/m5max/t_lead_comp_job.py`. Quality: `.cache/m5max/t_lead_quiz_job.py`. Results: `.cache/m5max/results/t-lead-comp-*.json`, `t-lead-quiz-uzu.json`. All private.

MetalPort is independent of the projects named here. [Licences and notes](../THIRD_PARTY.md#ideas-and-comparisons).
