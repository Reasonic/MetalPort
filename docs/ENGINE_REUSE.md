# Reusing prompt state during verification

[Native engine guide](NATIVE_ENGINE.md) · [Raw M5 measurements](../evidence/engine/reuse-and-depth.json) · [Verification kernels](VERIFICATION_SCHEDULES.md)

An unchanged 16K order list took **17.95 seconds** on its second request, down from **37.23 seconds** on the first. The worker still generated and verified all 1,024 answer tokens. The saving came from skipping most of the prompt. The same technique has little value for unrelated requests.

## What changes

The cache lives in a single Python `Engine` instance. It matches exact token IDs and the sequence of prompt batch boundaries. A stored result for a different shape can change floating-point reductions, even when the text is identical. The worker restores the longest eligible prefix and executes the remaining batches as usual.

* **Lookup** rebuilds a request-local index from committed IDs. It can share target checkpoints with direct generation.
* **Stateful plugins** opt in with their own checkpoint hooks. The Qwen4 plugin restores the draft sequence and the preceding target hidden row. The runtime keeps target-only and paired snapshots separate, requires both positions to match and discards an incomplete restore. The final batch still runs so that the correct output mask is applied.
* **Memory** covers both histories, IDs and batch boundaries within one shared limit. Up to four snapshots can coexist. A checkpoint that cannot fit is skipped. Model weights, active contexts and scratch space are additional. There is no disk or cross-session cache.

A separate mixed-mode audit reused a direct checkpoint from lookup, then forced a fresh MTP evaluation before reusing its paired snapshot. Returning to direct restored the original prefix. Shrinking the budget to 1 MiB and resetting the worker both forced fresh evaluations. The short four-token plugin input also ran fresh because it had no pre-tail boundary. Every comparison retained the direct scores.

## M5 measurements

All measurements used a 10-core M5 with 32 GB, b13044, the experimental Q6 + Q8 verifier, host selection and greedy generation. Time starts with the prompt already tokenized in a resident worker. The first request in each pair starts with an empty cache and includes snapshot creation. The repeat includes restore time. These timings include score auditing. They exclude model loading and Python IPC. They cannot predict fresh prompt throughput.

| Model and task | Reused / input | Snapshot MiB | First token, empty → warm | Whole answer, empty → warm |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 360M, tool-call text | 4,096 / 4,608 | 160.1 | 649 → 107 ms | 796 → 248 ms |
| Qwen2.5 1.5B, tool-call text | 4,096 / 4,608 | 112.1 | 1,661 → 221 ms | 2,135 → 693 ms |
| Qwen3.5 0.8B, tool-call text | 4,604 / 4,608 | 76.2 | 844 → 14 ms | 1,033 → 202 ms |
| Qwen4 35B A3B, multilingual tickets | 4,092 / 4,096 | 180.1 | 4,643 → 115 ms | 10.30 → 5.54 s |
| Qwen4 35B A3B, orders | 16,380 / 16,384 | 511.3 | 19,444 → 257 ms | 37.23 → 17.95 s |
| Qwen4 35B A3B, code | 32,764 / 32,768 | 952.9 | 40,593 → 385 ms | 62.65 → 22.20 s |

The three smaller models used suffix lookup at depth three, a 512 MiB budget and 64 output tokens. Values are medians over five empty-then-warm pairs. Qwen4 used its explicit MTP plugin, a 65,536-row draft shortlist, replay, depth three and a 1,024 MiB budget. Each Qwen4 fixture had **one pair**. Tickets generated 192 tokens and the other two generated 1,024 each. Only the draft shortlist was restricted. The target evaluated its full vocabulary.

Every pair matched fresh direct generation on output IDs, text and the digest of all retained FP32 scores. The draft counts, accepted counts, verification widths and rejection counts also agreed between empty and warm requests. Tickets had 78 rejections, orders 107 and code 214. The three smaller models and tickets also passed an edited last-token check against fresh execution. The two long runs matched the [earlier direct score reference](../evidence/qwen4/verification-logits.json).

### Fresh Qwen4 requests

| Workload | Direct prompt / decode tokens per second | MTP with checkpoint creation, prompt / decode | Direct time | MTP time |
| --- | ---: | ---: | ---: | ---: |
| Tickets | 927 / 35.1 | 883 / 33.7 | 9.86 s | 10.30 s |
| Orders | 901 / 33.9 | 843 / 57.5 | 48.32 s | 37.23 s |
| Code | 869 / 33.3 | 807 / 46.4 | 68.46 s | 62.65 s |

The direct run had caching disabled. This compares two complete configurations. It cannot isolate the cost of writing a checkpoint. Direct won on fresh tickets, so speculative generation and caching both remain opt-in.

## Choosing a depth

The [calibration experiment](../validation/gguf/engine_depth.py) compared depths three and seven on two independent copy prompts. Each depth had five fresh pairs per prompt against direct generation, with a separate retained-score check. The selection policy maximizes the smaller of the two qualifying median savings. Measurements are local to a worker and disappear on reset. The 3% gate is relative to direct generation. Small differences between qualifying depths can reflect measurement noise.

| Model | Depth 3 savings, two prompts | Depth 7 savings, two prompts | Held-out copy | Unrelated prose |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 360M | 49.1%, 49.0% | 49.8%, 49.6% | 7 | Direct |
| Qwen2.5 1.5B | 16.7%, 16.5% | 3.9%, 3.9% | 3 | Direct |
| Qwen3.5 0.8B | 10.4%, 10.5% | 8.1%, 8.6% | 3 | Direct |

These percentages compare lookup with direct generation on calibration data. They do not measure an additional gain over fixed depth three. All six held-out requests matched direct IDs, text and retained scores. The automatic policy selected lookup on similar copy tasks and left unrelated requests on the direct path. This experiment used a 4,096-token context and 64 output tokens.

## Verifier limits

A separate diagnostic worker received the recorded answer as perfect guesses. The 16K orders case at width eight reached **84.6 tokens/s** with score hashing and **88.0 tokens/s** without it. The audited scores matched direct execution and both runs produced identical IDs. These measurements bypass drafting and cannot be obtained by asking the production worker to generate an unknown answer.

A temporary wider build expanded the multi-output projection guards and recurrent rollback capacity to support up to 16 target rows. The 4K tickets score audit reached 81.2, 77.3 and 75.2 tokens/s at widths 8, 12 and 16 respectively. These single runs reused the prompt and all three matched the direct score digest. The wider dispatch experiment stayed outside production. Simply increasing the verification width did not make 90 generated tokens/s feasible on these tests.

## Prompt projection experiment

The four-stream Q6_K gate normally unpacks 32 input weights at a time. Increasing the step to 128 reuses the existing 16 KiB of threadgroup memory and reduces synchronization. The shape and quantization checks on the original fused gate still apply. The selection depends on tensor properties and GPU support. It does not read a model name.

| Input width × output features × tokens | Standard step | Step 128 | Time saved |
| --- | ---: | ---: | ---: |
| 256 × 2,048 × 2,048 | 1.214 ms | 1.142 ms | 5.9% |
| 256 × 2,048 × 2,044 | 1.213 ms | 1.142 ms | 5.8% |
| 512 × 1,024 × 1,024 | 0.717 ms | 0.666 ms | 7.1% |
| 512 × 1,024 × 257 | 0.358 ms | 0.351 ms | 1.9% |
| 1,024 × 1,024 × 64 | 0.327 ms | 0.303 ms | 7.2% |

Four alternating rounds tested the control, double buffering, steps 64 and 128, and double buffering at step 64. Each round used 16 warmups and 65 measurements per case. The full tensor digests matched on all seven cases, including a short input and a visible intermediate that require fallback. These figures apply only to the gate operation.

### Full-model check with caching off

The two builds used identical Qwen4 weights, proposals, stock prompt boundaries, draft settings and 1,024 output tokens. Each case ran once per build, control first on orders and candidate first on code. The FP32 digests, text, IDs and proposal counts matched. Both builds used host score auditing.

| Workload | Prompt tokens/s, standard → step 128 | Decode tokens/s | Worker time |
| --- | ---: | ---: | ---: |
| 16K orders | 873.2 → 858.8 | 57.7 → 57.3 | 36.50 → 36.92 s |
| 32K code | 827.8 → 829.0 | 46.8 → 46.7 | 61.44 → 61.45 s |

The faster isolated gate gave no measurable whole-request advantage. Keep step 32. The 16K control spent 15.15 seconds in target verification alone. At 90 generated tokens/s the entire 1,023-token decode after the first token has 11.37 seconds available. With the other measured costs fixed, verification would have to fall to about 8.79 seconds. Prompt processing would need to fall from 18.76 to 10.24 seconds to meet 1,600 prompt tokens/s.

## Reproduce

Use the [native engine build prerequisites](NATIVE_ENGINE.md#build-and-try-it). Here `small` is a local smaller GGUF, `model` is the first Qwen4 shard and `fixture` contains a validated stock control with recorded IDs. The online worker receives only the input part of each stock fixture. Use a fresh output directory for each build. Add `--gate-step 128` to the build command to try the experimental projection. The standard step remains 32.

```sh
python -m validation.gguf.build_engine --source "$src" --release "$release" \
    --out "$backend" --verification q6-q8 --plugin qwen4-mtp
python -m validation.gguf.engine_reuse --model "$small" --backend "$backend" \
    --repeat 5 --output reuse.json
python -m validation.gguf.engine_depth --model "$small" --backend "$backend" \
    --output depths.json
python -m validation.gguf.engine_reuse --model "$model" --backend "$backend" \
    --folder "$fixture" --output reuse-qwen4.json
python -m validation.gguf.build_gate_tiles --source "$src" --release "$release" --out "$tiles"
python -m validation.gguf.screen_schedules gate-tiles "$tiles" gate-tiles.json --rounds 4
```
