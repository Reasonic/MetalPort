# Dense projections and routed experts

The opt-in [MetalPort FP8 kernel on M2](../validation/fp8_reuse/README.md) reduced the time to process 2,048 vectors through DeepSeek-R1's query projection from 217.04 to 87.67 ms and through one expert from 923.19 to 357.29 ms. The original and optimized Metal outputs matched byte for byte. These are single-operation tests using resident checkpoint weights. A full request also includes routing, other layers and memory transfers.

## Whole Qwen4 requests on the base M5

**Keep the current defaults.** Only the paired Q5/Q6 change reduced total time at both lengths. It saved about a third of a second at 16K and one second at 32K, below the 3% promotion threshold. The other three changes increased latency.

The M5 with 32 GB used Qwen4-35B-A3B UD-IQ4_XS, the same full target, MTP plugin, three draft steps and a 65,536-row draft shortlist. The GGUF weights and GPU operations differ from the M2 FP8 experiment. Every candidate ran against its own unchanged control on the same machine. Each prompt length has five complete alternating pairs, fresh prompts and 1,024 greedy output tokens per call. Worker times exclude model loading and include the score audit. Incomplete pairs were repeated after resource holds.

| Change | Input | Prompt tokens/s | Generated tokens/s | Worker seconds | Paired time saved |
|---|---:|---:|---:|---:|---:|
| Paired Q5 and Q6 verification | 16K | 871.8 → 867.9 | 57.83 → 59.13 | 36.57 → 36.18 | +0.94% |
| Paired Q5 and Q6 verification | 32K | 810.0 → 821.3 | 46.92 → 48.08 | 62.20 → 61.18 | +1.64% |
| One SIMD group per 16 Q5 rows | 16K | 857.7 → 493.5 | 57.70 → 57.47 | 36.83 → 50.95 | −38.30% |
| One SIMD group per 16 Q5 rows | 32K | 807.8 → 473.2 | 46.19 → 46.32 | 62.80 → 91.35 | −45.46% |
| Split IQ4 expert gate and up columns | 16K | 868.0 → 862.0 | 57.83 → 57.34 | 36.53 → 36.87 | −1.02% |
| Split IQ4 expert gate and up columns | 32K | 823.1 → 806.5 | 47.04 → 46.89 | 61.57 → 62.45 | −1.67% |
| Stage four Q5 planes at once | 16K | 865.6 → 738.6 | 57.82 → 57.67 | 36.66 → 39.98 | −9.02% |
| Stage four Q5 planes at once | 32K | 817.5 → 696.6 | 46.97 → 46.73 | 61.87 → 68.91 | −11.16% |

Throughput and time are medians of individual runs. Time saved is the median of the within-pair percentages. See [all forty pairs, hashes, variation and decisions](../evidence/engine/dense-expert-m5.json). All 40 matched on inputs, generated tokens, text and retained full-vocabulary FP32 scores. None passed timing, so the independent-model runs and forced rollback gate were not reached.

## What we learned

* **Short verification.** Paired Q5 and Q6 schedules reduced median target time from 15.11 to 14.73 s at 16K and from 18.66 to 18.10 s at 32K. Even with those gains, generation remained well below 90 tokens/s.
* **Prompt processing.** Both new Q5 schedules aimed to reduce the cost of synchronization. The narrower layout also reduced reuse of activations across rows. The four-plane layout increased scratch storage. The measured slowdown is concentrated in prompt processing. These tests did not isolate each hardware cost.
* **MoE.** The new gate and up schedule splits columns between groups for experts with 65–128 assignments. This can reduce weight decoding at the cost of extra activation reads. The experiment did not measure the actual routing histogram. Measure the fraction of eligible work before expanding this strategy to the down projection.

## Where the M5 spends time

[Fresh diagnostic traces for 16K and 32K](../evidence/engine/dense-expert-profile.json) split command buffers to measure GPU intervals. These are mean milliseconds per sampled graph on the unchanged control. Dense totals include operations encoded in the same interval. Each interval contributes to just one category. Percentages describe sampled GPU time and cannot be multiplied directly by request duration to predict savings.

| Graph | Dense | Experts | Combined share | All operations |
|---|---:|---:|---:|---:|
| 16K prompt, 2,048 inputs | 721.45 | 482.89 | 52.1% | 2,313.09 |
| 32K prompt, 2,048 inputs | 718.39 | 495.26 | 52.9% | 2,292.51 |
| 16K verification, four tokens | 29.63 | 12.63 | 80.0% | 52.84 |
| 32K verification, four tokens | 29.61 | 12.38 | 79.0% | 53.15 |

Four-token verification accounted for 304 of 306 target calls at 16K and 371 of 373 at 32K. The Q5_K 2,048 → 12,288 projection alone consumed 10.26–10.28 ms per sampled verification graph. It took 260.25–260.47 ms per sampled prompt graph. The next expert experiment targets repeated work in four-token gate and up projections, with the same full target and score checks.
