# Splash 1.9.2 measured on the M5 Max

27 December 2026 · M5 Max, 40 GPU cores · Qwen4-35B-A3B UD-IQ4_XS · DFlash2 draft · one request at a time

For these measurements we ran the released program as a black box and read its public documentation. Separately, an [earlier review](SPLASH_DENSE.md) read parts of the public Apache-2.0 source of Splash 1.9.1. No Splash code was imported into MetalPort. The final comparison is in [M5_MAX_FINAL.md](M5_MAX_FINAL.md). Raw logs are private, in `.cache/m5max/team/runs/` under the run numbers given here. The MetalPort rows use the first frozen exact and optional builds. The final exact build reads prompts about 7% faster than `finalExactChain`.

## Time to read a prompt, ms

Median of 2 to 5 requests, nothing cached (143928, 150215, 165217).

| Tokens | 1 | 32 | 128 | 512 | 2K | 8K | 16K | 32K | 128K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Splash, default | 9.5 | 19 | 34 | 73 | 221 | 891 | 1,799 | 3,630 | 14,854 |
| Splash, no INT8 inputs | 9.5 | 19 | 36 | 82 | 266 | 1,081 | 2,175 | 4,384 | 17,863 |
| `fastTileChain`, not exact | 53 | 146 | 165 | 204 | 395 | 1,342 | 2,704 | 5,523 | – |
| `finalExactChain`, exact | 54 | 146 | 164 | 223 | 545 | 2,041 | 4,127 | 8,437 | – |

- INT8 inputs save Splash 17% from 2K tokens up, 11% at 512 and nothing below about 100.
- A longer history costs it almost nothing: 221 ms per 2,048 tokens at the start, 232 on average over 128K.
- It has no step at 17 tokens. Ours was 43 ms.

## Time per generation cycle, ms

Draft, check and CPU together, 300 tokens of real context (160414). Rows are the drafted tokens plus one, inferred from its counters.

| Rows | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Splash | 9.92 | 10.52 | 10.96 | 11.60 | 12.08 | 12.70 | 13.01 | 13.38 |

One more row costs 0.52 ms. The step table that Splash prints at its start shows 0.2 ms and is too cheap for real text. Do not use it as a target.

## Twelve everyday prompts, 512 tokens each

| | Tokens/s | ms per cycle | Tokens per cycle | All 12 requests |
|---|---:|---:|---:|---:|
| Splash, default (151248) | 277 | 13.26 | 3.68 | 30.0 s |
| Splash, always 8 rows (164248) | 276 | 12.37 | 3.42 | 30.3 s |
| Splash, no INT8 inputs (164248) | 271 | 13.06 | 3.55 | 31.8 s |
| `fastTileChain`, not exact (151248) | 174 | 15.01 | 2.61 | 47.7 s |
| `finalExactChain`, exact (151248) | 162 | 16.07 | 2.61 | 55.7 s |

One round per job. Splash won all 12. Its default varies from run to run, for example 360 and 308 tokens/s on the same prompt.

## Quality

| 144 questions (153905, 162854, 173233, 173722) | Fully right | Facts found, of 240 |
|---|---:|---:|
| Splash, default | 98 | 221 |
| Splash, no INT8 inputs | 96 | 219 |
| MetalPort `exactStack` | 97 | 223 |

A loss under about 7 points would not show (estimate). Its interface refuses token probabilities, so perplexity could not be measured.

## Memory and start

Splash was ready in 2.1 s and ours in 5.6 to 5.8 s, with files already in the system's cache (163733). Splash's peak footprint was 21.8 to 22.0 GB plus 0.6 to 0.7 GB for its server. Our peak resident memory was 23.1 to 24.3 GB. These are different measures and only roughly comparable.

## What this means for MetalPort

1. **Eight rows are enough.** Trees up to 16 rows and choosing rows by cost brought Splash nothing measurable for one user.
2. **DFlash2 pays only when the check is cheap.** Today check and draft take about 19 ms at 8 rows, about 3% better than now at Splash's tokens per cycle. At 13 ms it would save about a third of the generation time (calculated).
3. **16-bit streams and fewer small operations.** Splash states 3 to 4% of prompt time for the streams and up to 2.8% per cycle for merging operations, on its own test machines. Our own measurements suggest more for us, because more of our work is still 32-bit.

Not measured: a cold start from disk, our builds at 64K and 128K tokens, and which of Splash's layers are faster.

MetalPort is independent of the projects named here. [Licences and notes](../THIRD_PARTY.md#ideas-and-comparisons).
