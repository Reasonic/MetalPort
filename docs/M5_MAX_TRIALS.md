# M5 Max trial ledger

See the [MacBook M5 test plan](M5_MAX_RETEST.md) for controls and commands. Last local backup at 2026-12-27 02:52 UTC.

The two savings columns show median percent time saved ± median absolute deviation in percentage points. Positive means faster. A partial result is provisional. Each complete trial contains five alternating comparisons at each prompt length. Every successful pair matches the target output, retained scores and proposal work.

| Change | Pairs | 16K saved | 32K saved | Base M5 action |
|---|---:|---:|---:|---|
| `activeTiles` | 10/10 | -0.51% ± 0.36 | -0.21% ± 0.20 | Hold unless the MacBook profile differs |
| `censusQ6` | 10/10 | — | — | Diagnostic counts only, retest without counters |
| `censusTail` | 10/10 | — | — | Diagnostic counts only, retest without counters |
| `cohort4` | 10/10 | -0.18% ± 0.19 | -0.06% ± 0.10 | Hold unless the MacBook profile differs |
| `compact16` | 10/10 | -0.23% ± 0.14 | +0.30% ± 0.10 | Hold unless the MacBook profile differs |
| `compactReplay` | 10/10 | +5.75% ± 0.20 | +5.81% ± 0.16 | Hold after independent checks (Invalid evidence (Independent regression on code)) |
| `exchange2` | 10/10 | +0.88% ± 0.18 | +0.87% ± 0.22 | Retest consistent gain below gate, keep disabled |
| `exchange4` | 10/10 | +0.58% ± 0.48 | +0.83% ± 0.08 | Hold unless the MacBook profile differs |
| `featurequad` | 10/10 | -5.79% ± 0.20 | -4.45% ± 0.41 | Hold unless the MacBook profile differs |
| `halves2x4` | 10/10 | +0.78% ± 0.14 | +0.80% ± 0.04 | Retest consistent gain below gate, keep disabled |
| `headerpairs` | 10/10 | -0.74% ± 0.38 | -0.56% ± 0.32 | Hold unless the MacBook profile differs |
| `iq4scale8` | 10/10 | +0.61% ± 0.25 | +0.58% ± 0.18 | Hold unless the MacBook profile differs |
| `longGateLaunch` | 10/10 | +4.25% ± 0.19 | +4.11% ± 0.17 | Priority retest on MacBook |
| `longRowsLaunch` | 10/10 | +4.44% ± 0.24 | +4.60% ± 0.12 | Hold after independent checks (Invalid evidence (Independent regression on code)) |
| `maskonce` | 10/10 | -0.16% ± 0.35 | -0.08% ± 0.10 | Hold unless the MacBook profile differs |
| `neighborPair2` | 10/10 | +1.84% ± 0.23 | +1.55% ± 0.13 | Retest consistent gain below gate, keep disabled |
| `neighborPair4` | 10/10 | +1.55% ± 0.42 | +1.33% ± 0.24 | Retest consistent gain below gate, keep disabled |
| `neighborPlan2` | 10/10 | +2.63% ± 0.37 | +2.68% ± 0.09 | Retest consistent gain below gate, keep disabled |
| `np2adaptivechunks` | 10/10 | +3.27% ± 0.15 | +3.28% ± 0.05 | Priority retest on MacBook |
| `np2earlycommit` | 10/10 | +3.38% ± 0.10 | +3.11% ± 0.12 | Priority retest on MacBook |
| `np2launch` | 10/10 | +3.66% ± 0.11 | +3.15% ± 0.10 | Priority retest on MacBook |
| `np2parallelrows` | 10/10 | +3.95% ± 0.17 | +3.83% ± 0.20 | Hold after independent checks (Invalid evidence (Independent regression on copy)) |
| `np2pipelinedgate` | 10/10 | +3.89% ± 0.21 | +3.38% ± 0.15 | Hold after independent checks (Invalid evidence (Independent regression on code)) |
| `pairedtiles` | 10/10 | -0.28% ± 0.03 | -0.21% ± 0.05 | Hold unless the MacBook profile differs |
| `pitch128` | 10/10 | -0.43% ± 0.36 | -0.27% ± 0.22 | Hold unless the MacBook profile differs |
| `proofCompactInput` | 10/10 | +5.10% ± 0.10 | +5.22% ± 0.20 | Priority retest on MacBook |
| `q6both` | 10/10 | +1.10% ± 0.08 | +1.29% ± 0.10 | Retest consistent gain below gate, keep disabled |
| `reorder4` | 10/10 | -0.82% ± 0.25 | -0.67% ± 0.05 | Hold unless the MacBook profile differs |
| `replayFold` | 10/10 | +4.92% ± 0.03 | +5.26% ± 0.09 | Priority retest on MacBook |
| `routelate` | 10/10 | +0.01% ± 0.10 | +0.63% ± 0.23 | Hold unless the MacBook profile differs |
| `routes4cols4` | 10/10 | -0.29% ± 0.15 | -0.62% ± 0.32 | Hold unless the MacBook profile differs |
| `routetail` | 10/10 | +0.07% ± 0.14 | +0.69% ± 0.08 | Hold unless the MacBook profile differs |
| `save` | 10/10 | -0.11% ± 0.09 | +0.23% ± 0.01 | Hold unless the MacBook profile differs |
| `stream2` | 10/10 | -0.91% ± 0.04 | -0.07% ± 0.16 | Hold unless the MacBook profile differs |
| `swapgrid` | 10/10 | -0.70% ± 0.38 | -0.53% ± 0.11 | Hold unless the MacBook profile differs |
| `tokenPlan` | 10/10 | +2.49% ± 0.12 | +2.64% ± 0.03 | Retest consistent gain below gate, keep disabled |
| `tokenPrompt` | 10/10 | +2.17% ± 0.05 | +2.31% ± 0.08 | Retest consistent gain below gate, keep disabled |
| `tokenScale` | 10/10 | +2.06% ± 0.05 | +1.84% ± 0.18 | Retest consistent gain below gate, keep disabled |
| `tokenTiles` | 10/10 | +1.90% ± 0.18 | +2.31% ± 0.12 | Retest consistent gain below gate, keep disabled |
| `tokenVerify` | 10/10 | +2.22% ± 0.02 | +2.20% ± 0.14 | Retest consistent gain below gate, keep disabled |
| `tokenhalf2` | 10/10 | +1.59% ± 0.11 | +1.38% ± 0.17 | Retest consistent gain below gate, keep disabled |
| `tokenhalf4` | 10/10 | +1.67% ± 0.22 | +1.48% ± 0.19 | Retest consistent gain below gate, keep disabled |
| `valuequad` | 10/10 | -0.28% ± 0.08 | +0.35% ± 0.05 | Hold unless the MacBook profile differs |

## Independent model checks

Each percentage is median request time saved over the lab control in five alternating pairs using lookup speculation. These short requests include worker communication. The three additional prompts compare input, output and retained score digests against the baseline. Each build has one separate forced rollback test on Qwen4, shared across rows.

| Change | Model | Copy | Code | Additional prompts | Qwen4 rollback |
|---|---|---:|---:|---:|---:|
| `compactReplay` | SmolLM2-360M | +2.81% | +2.81% | 3/3 | 7/7 |
| `compactReplay` | Qwen2.5-1.5B | +0.54% | -0.28% | 3/3 | 7/7 |
| `compactReplay` | Qwen3.5-0.8B | +1.03% | +0.04% | 3/3 | 7/7 |
| `longGateLaunch` | SmolLM2-360M | +2.24% | +1.76% | 3/3 | 7/7 |
| `longGateLaunch` | Qwen2.5-1.5B | +1.35% | +0.20% | 3/3 | 7/7 |
| `longGateLaunch` | Qwen3.5-0.8B | +0.31% | +0.41% | 3/3 | 7/7 |
| `longRowsLaunch` | SmolLM2-360M | +3.02% | +3.46% | 3/3 | 7/7 |
| `longRowsLaunch` | Qwen2.5-1.5B | +0.65% | -0.04% | 3/3 | 7/7 |
| `longRowsLaunch` | Qwen3.5-0.8B | +1.45% | +1.32% | 3/3 | 7/7 |
| `np2adaptivechunks` | SmolLM2-360M | +2.21% | +2.00% | 3/3 | 7/7 |
| `np2adaptivechunks` | Qwen2.5-1.5B | +0.90% | +1.46% | 3/3 | 7/7 |
| `np2adaptivechunks` | Qwen3.5-0.8B | +1.49% | +1.25% | 3/3 | 7/7 |
| `np2earlycommit` | SmolLM2-360M | +3.58% | +3.51% | 3/3 | 7/7 |
| `np2earlycommit` | Qwen2.5-1.5B | +0.88% | +1.01% | 3/3 | 7/7 |
| `np2earlycommit` | Qwen3.5-0.8B | +1.35% | +1.34% | 3/3 | 7/7 |
| `np2launch` | SmolLM2-360M | +2.77% | +2.16% | 3/3 | 7/7 |
| `np2launch` | Qwen2.5-1.5B | +1.25% | +0.44% | 3/3 | 7/7 |
| `np2launch` | Qwen3.5-0.8B | +0.40% | +0.88% | 3/3 | 7/7 |
| `np2parallelrows` | SmolLM2-360M | -0.38% | -0.45% | 3/3 | 7/7 |
| `np2parallelrows` | Qwen2.5-1.5B | +0.26% | +0.09% | 3/3 | 7/7 |
| `np2parallelrows` | Qwen3.5-0.8B | +0.88% | +0.72% | 3/3 | 7/7 |
| `np2pipelinedgate` | SmolLM2-360M | +0.25% | -0.27% | 3/3 | 7/7 |
| `np2pipelinedgate` | Qwen2.5-1.5B | +0.10% | -0.01% | 3/3 | 7/7 |
| `np2pipelinedgate` | Qwen3.5-0.8B | -1.04% | -1.37% | 3/3 | 7/7 |
| `proofCompactInput` | SmolLM2-360M | +2.99% | +2.65% | 3/3 | 7/7 |
| `proofCompactInput` | Qwen2.5-1.5B | +0.73% | +0.31% | 3/3 | 7/7 |
| `proofCompactInput` | Qwen3.5-0.8B | +0.41% | +0.59% | 3/3 | 7/7 |
| `replayFold` | SmolLM2-360M | +2.84% | +2.56% | 3/3 | 7/7 |
| `replayFold` | Qwen2.5-1.5B | +1.13% | +0.10% | 3/3 | 7/7 |
| `replayFold` | Qwen3.5-0.8B | +2.10% | +0.91% | 3/3 | 7/7 |

## Diagnostic dispatch counts

Each row groups worker exits with identical counters. A count records a host path selection, not its duration. The instrumented build is excluded from timing decisions. See the [reuse analysis](M5_MAX_REUSE.md).

| Schedule | Workers | Prompt joint | Verification joint | Short Q6 | Prompt Q5 paired | Short GLU fallback | Other prompt pairs | Prompt rows summed across layers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| censusQ6 | 5 | 208 | 12239 | 24320 | 272 | 0 | 112 | 425880 |
| censusQ6 | 5 | 416 | 12803 | 29680 | 544 | 2116 | 224 | 851864 |
| censusTail | 5 | 320 | 12239 | 24320 | 272 | 0 | 0 | 655200 |
| censusTail | 5 | 640 | 12803 | 29680 | 544 | 2116 | 0 | 1310560 |

## Matched GitHub main comparison

[Public commit 0e98f4b](https://github.com/Reasonic/MetalPort/commit/0e98f4b28528f522e293a07d6e66a3df096ce57f) and lab builds use the same M5 Max, Qwen4-35B-A3B UD-IQ4_XS, b13044, Q6/Q8 verifier, MTP depth 3, 65,536 draft rows and replay. Each request starts with an empty cache and generates 1,024 tokens. Worker time excludes model loading. Each pair matches tokens, text, retained scores and proposal work. These independent builds measure version differences. Kernel qualification uses the separate single-change tests above.

Rates are median prompt / generation tokens per second. Times are medians. Savings are the median of paired percentage changes ± median absolute deviation in percentage points. A positive value means the lab was faster. Require five pairs per length and the 3% timing test on both lengths before claiming a meaningful gain.

| Lab build | Prompt | Pairs | Public rates | Lab rates | Public → lab time | Saved | Wins | Timing |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `base` | 16K | 5/5 | 3,290.2 / 148.8 | 3,292.1 / 148.8 | 11.862 → 11.853 s | +0.08% ± 0.20 | 3 | Below gate |
| `base` | 32K | 5/5 | 3,225.1 / 120.2 | 3,225.2 / 120.9 | 18.675 → 18.625 s | +0.23% ± 0.16 | 4 | Below gate |
| `halves2x4` | 16K | 5/5 | 3,290.5 / 149.4 | 3,289.9 / 150.9 | 11.827 → 11.761 s | +0.56% ± 0.10 | 5 | Below gate |
| `halves2x4` | 32K | 5/5 | 3,225.4 / 120.5 | 3,224.6 / 122.6 | 18.652 → 18.505 s | +0.74% ± 0.07 | 5 | Below gate |
| `longGateLaunch` | 16K | 5/5 | 3,291.4 / 148.7 | 3,423.8 / 155.4 | 11.864 → 11.371 s | +4.15% ± 0.16 | 5 | Pass |
| `longGateLaunch` | 32K | 5/5 | 3,224.1 / 120.6 | 3,354.0 / 126.9 | 18.655 → 17.834 s | +4.28% ± 0.16 | 5 | Pass |
| `neighborPlan2` | 16K | 5/5 | 3,290.6 / 149.2 | 3,351.3 / 154.0 | 11.840 → 11.535 s | +2.61% ± 0.08 | 5 | Below gate |
| `neighborPlan2` | 32K | 5/5 | 3,223.8 / 121.2 | 3,282.2 / 125.0 | 18.609 → 18.168 s | +2.37% ± 0.17 | 5 | Below gate |
| `np2adaptivechunks` | 16K | 5/5 | 3,287.6 / 148.7 | 3,348.2 / 156.3 | 11.866 → 11.440 s | +3.71% ± 0.12 | 5 | Pass |
| `np2adaptivechunks` | 32K | 5/5 | 3,225.9 / 120.8 | 3,281.1 / 127.5 | 18.632 → 18.013 s | +3.26% ± 0.25 | 5 | Pass |
| `np2earlycommit` | 16K | 5/5 | 3,290.9 / 148.9 | 3,351.3 / 155.9 | 11.851 → 11.451 s | +3.37% ± 0.15 | 5 | Pass |
| `np2earlycommit` | 32K | 5/5 | 3,224.1 / 120.9 | 3,282.1 / 127.1 | 18.633 → 18.036 s | +3.16% ± 0.12 | 5 | Pass |
| `np2launch` | 16K | 5/5 | 3,290.0 / 149.5 | 3,350.3 / 156.9 | 11.828 → 11.415 s | +3.48% ± 0.08 | 5 | Pass |
| `np2launch` | 32K | 5/5 | 3,223.2 / 121.0 | 3,281.7 / 127.2 | 18.626 → 18.032 s | +3.24% ± 0.14 | 5 | Pass |
| `proofCompactInput` | 16K | 5/5 | 3,291.9 / 149.1 | 3,475.9 / 155.8 | 11.844 → 11.280 s | +4.77% ± 0.22 | 5 | Pass |
| `proofCompactInput` | 32K | 5/5 | 3,223.8 / 121.1 | 3,404.0 / 127.2 | 18.619 → 17.673 s | +5.08% ± 0.03 | 5 | Pass |
| `replayFold` | 16K | 5/5 | 3,283.3 / 149.0 | 3,418.6 / 158.6 | 11.857 → 11.252 s | +5.03% ± 0.11 | 5 | Pass |
| `replayFold` | 32K | 5/5 | 3,221.0 / 120.6 | 3,351.3 / 128.5 | 18.666 → 17.746 s | +5.05% ± 0.10 | 5 | Pass |
| `tokenPlan` | 16K | 5/5 | 3,290.7 / 148.5 | 3,351.0 / 152.6 | 11.870 → 11.597 s | +2.55% ± 0.26 | 5 | Below gate |
| `tokenPlan` | 32K | 5/5 | 3,222.9 / 120.5 | 3,281.6 / 125.1 | 18.662 → 18.167 s | +2.61% ± 0.10 | 5 | Below gate |
| `tokenPrompt` | 16K | 5/5 | 3,290.1 / 148.5 | 3,351.8 / 153.1 | 11.868 → 11.575 s | +2.50% ± 0.11 | 5 | Below gate |
| `tokenPrompt` | 32K | 5/5 | 3,224.1 / 120.5 | 3,281.9 / 125.1 | 18.654 → 18.166 s | +2.64% ± 0.05 | 5 | Below gate |
| `tokenScale` | 16K | 5/5 | 3,289.7 / 148.7 | 3,320.7 / 153.2 | 11.866 → 11.616 s | +2.10% ± 0.08 | 5 | Below gate |
| `tokenScale` | 32K | 5/5 | 3,224.9 / 120.4 | 3,254.2 / 124.8 | 18.653 → 18.273 s | +1.90% ± 0.20 | 5 | Below gate |
| `tokenhalf4` | 16K | 5/5 | 3,290.4 / 149.0 | 3,291.0 / 153.0 | 11.851 → 11.666 s | +1.67% ± 0.23 | 5 | Below gate |
| `tokenhalf4` | 32K | 5/5 | 3,224.9 / 120.5 | 3,223.8 / 123.8 | 18.664 → 18.424 s | +1.27% ± 0.21 | 5 | Below gate |

## Direct comparison of `np2launch` against `np2earlycommit`

10/10 matched pairs. Time saved at 16K was +0.12% ± 0.13 and at 32K was -0.08% ± 0.15. A comparison between two experimental builds does not replace the original control or GitHub comparison.

## Muse Glimmer compatibility check

The Qwen4 verification build produced identical 128-token output and text on the 2K code input but different retained scores. Its performance result is excluded.

### Component isolation on the coding input

| Library choice | Output IDs | First score row | Full score digest |
|---|---|---|---|
| stock | Match | Match | Match |
| lab | Match | Mismatch | Mismatch |
| runtime | Match | Match | Match |
| metal | Match | Mismatch | Mismatch |
| schedule | Match | Match | Match |

## Muse Glimmer 1.5 direct generation

The same native harness loads stock b13044 libraries and the experimental MetalPort libraries separately. Fresh caches, no speculation, 128 generated tokens, model loading excluded. Rates show prompt / generation tokens per second. Each pair must match output, text and score digests.

| Fixture | Pairs | Stock rates | Experimental rates | Saved |
|---|---:|---:|---:|---:|
| code 2048 | 5/5 | 780.1 / 33.6 | 779.7 / 33.7 | +0.11% |
| orders 16384 | 5/5 | 726.7 / 31.7 | 725.4 / 31.7 | +0.07% |
| source 32768 | 5/5 | 682.3 / 30.3 | 684.5 / 30.4 | +0.25% |

## Short experiments

Each row compares against its own reference. These trials prioritize follow-up work. A full comparison always starts with fresh pairs against the original lab control. Never add screen results to gains against GitHub.

| Change | Reference | Pairs | 16K saved | 32K saved | Next action |
|---|---|---:|---:|---:|---|
| `boundaryProof` | `longGateLaunch` | 2 | -0.01% | -0.36% | Defer |
| `bufferOffsets` | `longGateLaunch` | 2 | -0.09% | +0.00% | Defer |
| `compactReplay` | `longGateLaunch` | 2 | +1.77% | +1.67% | Separate full trial |
| `compactTwin` | `longGateLaunch` | 2 | -1.11% | +0.28% | Defer |
| `deltaTimePair` | `longGateLaunch` | 2 | -0.16% | -0.52% | Defer |
| `denseZOrder` | `longGateLaunch` | 2 | -1.54% | +0.27% | Defer |
| `dispatchBound` | `longGateLaunch` | 2 | +0.10% | -0.00% | Defer |
| `downNibble` | `longGateLaunch` | 2 | -0.39% | +0.23% | Defer |
| `expandGate` | `longGateLaunch` | 2 | +0.26% | -0.02% | Defer |
| `expertFold` | `longGateLaunch` | 2 | -1.30% | +0.35% | Defer |
| `expertLocality` | `longGateLaunch` | 2 | -1.11% | -0.49% | Defer |
| `fusionBits` | `longGateLaunch` | 2 | +0.37% | -0.11% | Defer |
| `fusionMemo` | `longGateLaunch` | 2 | +0.17% | +0.10% | Defer |
| `gateMixLocal` | `—` | 0 | — | — | Check error |
| `hideSkip` | `longGateLaunch` | 2 | -0.62% | -0.27% | Defer |
| `historyDirect` | `longGateLaunch` | 2 | -0.38% | +0.23% | Defer |
| `hostBlockAlias` | `control` | 2 | +0.56% | +0.69% | Defer |
| `hostBlockMax` | `—` | 0 | — | — | Library alias corrected in hostBlockAlias, no timing |
| `indexCoalesce` | `longGateLaunch` | 2 | -0.07% | +0.17% | Defer |
| `lastWriter` | `longGateLaunch` | 2 | +0.13% | -0.10% | Defer |
| `longGateLaunch` | `control` | 2 | +3.75% | +4.56% | Separate full trial |
| `longRowsLaunch` | `control` | 2 | +4.21% | +5.18% | Separate full trial |
| `mapOnce` | `—` | 0 | — | — | Check error |
| `mapTickets` | `longGateLaunch` | 2 | +0.04% | -0.20% | Defer |
| `maskTickets` | `longGateLaunch` | 2 | -0.16% | +0.16% | Defer |
| `normGate` | `longGateLaunch` | 2 | -0.26% | +0.01% | Defer |
| `np2adaptivechunks` | `neighborPlan2` | 2 | +0.73% | +0.90% | Separate full trial |
| `np2earlycommit` | `neighborPlan2` | 2 | +0.90% | +0.58% | Separate full trial |
| `np2fan128` | `neighborPlan2` | 2 | -3.13% | -0.59% | Defer |
| `np2fewercommits` | `neighborPlan2` | 4 | +0.13% | +0.36% | Defer |
| `np2launch` | `neighborPlan2` | 2 | +0.80% | +0.62% | Separate full trial |
| `np2nearTokens` | `neighborPlan2` | 2 | -0.34% | -0.11% | Defer |
| `np2parallelrows` | `neighborPlan2` | 2 | +0.63% | +1.33% | Separate full trial |
| `np2pipelinedgate` | `neighborPlan2` | 2 | +0.38% | +1.28% | Separate full trial |
| `np2privateStrip` | `neighborPlan2` | 2 | -7.12% | -6.47% | Defer |
| `np2quad2` | `—` | 0 | — | — | Reject, failed exactness |
| `np2reorder2` | `neighborPlan2` | 2 | -1.48% | -0.83% | Defer |
| `np2stripeload` | `neighborPlan2` | 2 | -0.18% | -0.28% | Defer |
| `pairFilter` | `longGateLaunch` | 2 | +0.58% | +0.48% | Defer |
| `panelDrain` | `longGateLaunch` | 2 | -0.95% | +0.12% | Defer |
| `pipelineReady` | `longGateLaunch` | 2 | -0.47% | -0.11% | Defer |
| `proofAlignedQ8` | `longGateLaunch` | 2 | -1.10% | -0.03% | Defer |
| `proofCompactInput` | `longGateLaunch` | 4 | +0.88% | +0.78% | Separate full trial |
| `proofDirectDown` | `longGateLaunch` | 2 | -1.45% | -0.02% | Defer |
| `proofGateMix` | `longGateLaunch` | 2 | -0.70% | +0.15% | Defer |
| `proofGraphWalk` | `longGateLaunch` | 2 | +0.09% | +0.17% | Defer |
| `proofKeyGather` | `longGateLaunch` | 2 | +0.18% | +0.01% | Defer |
| `proofPanelShare` | `longGateLaunch` | 2 | -6.78% | -5.49% | Defer |
| `proofQueryInputs` | `longGateLaunch` | 2 | -0.73% | +0.12% | Defer |
| `proofRouteHoles` | `longGateLaunch` | 2 | +0.10% | -0.13% | Defer |
| `q5Groups` | `—` | 0 | — | — | Reject, failed exactness |
| `q5Payload` | `—` | 0 | — | — | Reject, failed exactness |
| `q5RegisterInput` | `—` | 0 | — | — | Check error |
| `q5SharedAffine` | `longGateLaunch` | 2 | -2.03% | -0.08% | Defer |
| `q6ByteDecode` | `—` | 0 | — | — | Reject, failed exactness |
| `q8Handoff` | `longGateLaunch` | 2 | -0.40% | +0.22% | Defer |
| `q8Outer` | `—` | 0 | — | — | Reject, failed exactness |
| `q8Pipeline` | `longGateLaunch` | 2 | -0.70% | +0.23% | Defer |
| `q8PromptGlu` | `longGateLaunch` | 2 | -0.99% | -0.07% | Defer |
| `q8TailPanel` | `longGateLaunch` | 2 | -0.52% | +0.21% | Defer |
| `registerCheck` | `—` | 0 | — | — | Check error |
| `registerScatter` | `—` | 0 | — | — | Check error |
| `registerSpecialized` | `longGateLaunch` | 2 | -20.00% | -18.66% | Defer |
| `registerStrip` | `—` | 0 | — | — | Check error |
| `replayFold` | `longGateLaunch` | 4 | +1.03% | +0.89% | Separate full trial |
| `rmsOnce` | `longGateLaunch` | 2 | -0.23% | -0.29% | Defer |
| `routeVote` | `—` | 0 | — | — | Check error |
| `scaleBroadcast` | `longGateLaunch` | 2 | -0.13% | +0.03% | Defer |
| `scatterBounds` | `longGateLaunch` | 2 | -3.22% | -0.63% | Defer |
| `skipTransfer` | `longGateLaunch` | 2 | -0.02% | -0.00% | Defer |
| `sparseMergeTail` | `longGateLaunch` | 2 | -0.11% | -0.26% | Defer |
| `stableMax` | `—` | 0 | — | — | Reject, failed exactness |
| `stateReuse` | `longGateLaunch` | 2 | -0.83% | -0.33% | Defer |
| `streamFold` | `longGateLaunch` | 2 | +0.30% | +0.48% | Defer |
| `streamInject` | `longGateLaunch` | 2 | -0.11% | -0.51% | Defer |
| `stridedSigmoid` | `longGateLaunch` | 2 | +0.73% | +0.53% | Defer |
| `verifyBiasShare` | `longGateLaunch` | 2 | -0.30% | -0.13% | Defer |
| `verifyGateFold` | `longGateLaunch` | 2 | +0.66% | +0.60% | Defer |
| `verifyRouteSums` | `longGateLaunch` | 2 | -0.84% | -0.59% | Defer |
| `verifyTraffic` | `longGateLaunch` | 2 | -0.10% | +0.29% | Defer |

## Where the screen saved time

Median paired milliseconds saved versus `longGateLaunch`. Negative values mean a slowdown. With one or two pairs per length these figures guide investigation only. A prompt change that wins solely during generation warrants an independent check. Phase medians can differ from the overall median.

| Change | Total pairs | 16K prompt | 16K generation | 16K total | 32K prompt | 32K generation | 32K total |
|---|---:|---:|---:|---:|---:|---:|---:|
| `boundaryProof` | 2 | +0.8 | -1.7 | -0.9 | +1.6 | -65.8 | -64.2 |
| `bufferOffsets` | 2 | +0.8 | -11.1 | -10.3 | +4.1 | -3.7 | +0.3 |
| `compactReplay` | 2 | +70.7 | +129.6 | +200.4 | +143.9 | +154.1 | +298.1 |
| `compactTwin` | 2 | -148.1 | +21.9 | -126.2 | -0.2 | +50.5 | +50.3 |
| `deltaTimePair` | 2 | -86.5 | +67.8 | -18.7 | -117.1 | +24.1 | -93.0 |
| `denseZOrder` | 2 | -226.4 | +51.0 | -175.4 | +23.7 | +24.5 | +48.1 |
| `dispatchBound` | 2 | -2.2 | +13.1 | +10.9 | +0.9 | -1.5 | -0.6 |
| `downNibble` | 2 | -69.1 | +24.8 | -44.3 | +19.2 | +21.8 | +40.9 |
| `expandGate` | 2 | -4.1 | +33.4 | +29.3 | +4.2 | -7.8 | -3.6 |
| `expertFold` | 2 | -150.7 | +3.1 | -147.6 | +15.2 | +46.7 | +62.0 |
| `expertLocality` | 2 | -114.1 | -12.4 | -126.5 | -63.7 | -23.6 | -87.2 |
| `fusionBits` | 2 | +0.7 | +41.0 | +41.7 | -2.8 | -16.8 | -19.6 |
| `fusionMemo` | 2 | -2.4 | +21.3 | +18.9 | +4.7 | +12.6 | +17.3 |
| `hideSkip` | 2 | -80.5 | +9.7 | -70.8 | -28.0 | -20.6 | -48.6 |
| `historyDirect` | 2 | +1.2 | -44.0 | -42.8 | -11.0 | +52.8 | +41.8 |
| `indexCoalesce` | 2 | +1.9 | -10.1 | -8.2 | +4.1 | +26.6 | +30.7 |
| `lastWriter` | 2 | +4.3 | +10.2 | +14.5 | -0.9 | -17.3 | -18.1 |
| `mapTickets` | 2 | -46.5 | +50.9 | +4.4 | +3.8 | -39.9 | -36.1 |
| `maskTickets` | 2 | +18.8 | -37.1 | -18.2 | +62.3 | -33.0 | +29.3 |
| `normGate` | 2 | +4.2 | -33.2 | -29.0 | +6.5 | -4.1 | +2.5 |
| `pairFilter` | 2 | +6.8 | +59.0 | +65.7 | +29.3 | +55.7 | +85.2 |
| `panelDrain` | 2 | -156.7 | +48.7 | -107.9 | -1.0 | +22.7 | +21.7 |
| `pipelineReady` | 2 | -1.2 | -52.5 | -53.7 | +3.7 | -22.3 | -18.7 |
| `proofAlignedQ8` | 2 | -74.2 | -50.4 | -124.6 | +51.3 | -56.2 | -4.9 |
| `proofCompactInput` | 4 | +26.7 | +73.6 | +100.2 | +140.1 | -0.7 | +139.3 |
| `proofDirectDown` | 2 | -160.4 | -3.7 | -164.0 | -10.7 | +7.8 | -2.9 |
| `proofGateMix` | 2 | -42.4 | -37.1 | -79.5 | +48.4 | -21.9 | +26.5 |
| `proofGraphWalk` | 2 | +6.3 | +4.0 | +10.4 | +3.3 | +27.6 | +30.8 |
| `proofKeyGather` | 2 | -12.8 | +32.9 | +20.1 | +20.5 | -19.4 | +1.1 |
| `proofPanelShare` | 2 | -817.5 | +45.0 | -772.5 | -975.1 | -3.0 | -978.1 |
| `proofQueryInputs` | 2 | -17.8 | -64.6 | -82.3 | +2.3 | +19.6 | +21.9 |
| `proofRouteHoles` | 2 | -5.5 | +17.0 | +11.6 | +1.4 | -24.0 | -22.5 |
| `q5SharedAffine` | 2 | -247.5 | +16.6 | -230.9 | -20.8 | +6.2 | -14.6 |
| `q8Handoff` | 2 | -7.4 | -38.0 | -45.5 | +7.6 | +31.4 | +39.0 |
| `q8Pipeline` | 2 | -91.9 | +12.6 | -79.3 | +32.1 | +9.3 | +41.4 |
| `q8PromptGlu` | 2 | -106.7 | -6.1 | -112.7 | -49.9 | +36.8 | -13.1 |
| `q8TailPanel` | 2 | -94.6 | +35.4 | -59.1 | +15.7 | +21.6 | +37.3 |
| `registerSpecialized` | 2 | -2343.9 | +65.8 | -2278.1 | -3357.1 | +25.1 | -3332.0 |
| `replayFold` | 4 | -5.0 | +122.3 | +117.2 | +9.9 | +149.8 | +159.6 |
| `rmsOnce` | 2 | -26.5 | +0.2 | -26.4 | +11.6 | -63.3 | -51.7 |
| `scaleBroadcast` | 2 | -12.2 | -2.6 | -14.9 | +13.0 | -7.8 | +5.1 |
| `scatterBounds` | 2 | -385.7 | +20.6 | -365.1 | -134.6 | +22.6 | -112.1 |
| `skipTransfer` | 2 | +4.8 | -7.4 | -2.6 | +9.6 | -9.7 | -0.1 |
| `sparseMergeTail` | 2 | -43.5 | +30.9 | -12.6 | -7.8 | -37.8 | -45.7 |
| `stateReuse` | 2 | -86.8 | -8.1 | -94.9 | -99.6 | +40.4 | -59.2 |
| `streamFold` | 2 | +5.9 | +28.6 | +34.4 | +42.2 | +44.2 | +86.4 |
| `streamInject` | 2 | -78.3 | +66.1 | -12.3 | -127.2 | +36.2 | -90.9 |
| `stridedSigmoid` | 2 | +46.7 | +36.7 | +83.5 | +93.4 | +2.3 | +95.7 |
| `verifyBiasShare` | 2 | -22.1 | -12.3 | -34.4 | -14.9 | -8.4 | -23.4 |
| `verifyGateFold` | 2 | -3.0 | +78.4 | +75.4 | +1.8 | +105.0 | +106.8 |
| `verifyRouteSums` | 2 | -38.6 | -56.7 | -95.3 | -3.4 | -101.7 | -105.1 |
| `verifyTraffic` | 2 | +1.4 | -12.9 | -11.5 | +12.8 | +38.7 | +51.5 |

## Fresh stock and native MTP comparison

Measured with different prediction work. This comparison cannot qualify an individual kernel for promotion. It uses independent server and worker timing boundaries.

| Prompt | Pairs | Stock prompt / generation (tokens/s) | MTP prompt / generation (tokens/s) | Median request time (stock → MTP) |
|---|---:|---:|---:|---:|
| 16K | 5/5 | 2,339.1 / 93.9 | 3,291.6 / 148.3 | 17.90 → 11.88 s |
| 32K | 5/5 | 2,298.9 / 91.2 | 3,223.9 / 120.8 | 25.47 → 18.64 s |

## Supplemental baseline checks

Each model check covers structured, multilingual and code prompts with direct generation, fallback from an incompatible MTP plugin and lookup. These checks apply to the lab baseline only. A candidate needs its own independent tests.

- [x] SmolLM2-360M
- [x] Qwen2.5-1.5B
- [x] Qwen3.5-0.8B
- [x] Forced rejection positions 1 to 7

Review the local error reports before treating any pending checks as complete.

## Rental GPU activity

One aggregate device utilization reading roughly every 11 seconds, including compilation, transfers and checks. The first and last UTC hours may be partial. Sampling started after the initial baselines.

| UTC hour | Samples | Mean busy | Peak busy | Samples at or above 90% | Samples below 10% |
|---|---:|---:|---:|---:|---:|
| 2026-12-26T19:00Z | 274 | 95.0% | 99% | 273 | 1 |
| 2026-12-26T20:00Z | 326 | 95.5% | 99% | 325 | 0 |
| 2026-12-26T21:00Z | 325 | 93.0% | 99% | 317 | 8 |
| 2026-12-26T22:00Z | 326 | 95.3% | 99% | 326 | 0 |
| 2026-12-26T23:00Z | 323 | 95.5% | 99% | 317 | 2 |
| 2026-12-27T00:00Z | 326 | 94.4% | 99% | 318 | 2 |
| 2026-12-27T01:00Z | 326 | 93.5% | 99% | 318 | 6 |
| 2026-12-27T02:00Z | 283 | 81.3% | 99% | 236 | 41 |
