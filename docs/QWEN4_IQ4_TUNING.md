# Qwen4 on M5 with UD-IQ4_XS

The [next 20 rounds](QWEN4_20_ROUNDS.md) tested fixed prefix checkpoints, additional input batch sizes and deeper speculative decoding.

On the 4,096-token order analysis, Qwen4 generated **54.46 tokens/s** with adaptive two-token drafting, up from **36.93 tokens/s**. The complete request finished **8.3% sooner**. The first token arrived **0.66 seconds later**. This setting makes the most sense when a substantial answer follows a relatively short prompt.

These are local llama.cpp Metal results for a 10-core Apple M5 with 32 GB unified memory on 18 December 2026. The [plain benchmark](QWEN4_BENCHMARK.md) contains the weight hashes, b13044 release and comparable NVIDIA results. The NVIDIA tests used no speculative decoding, so the tuned numbers here are for comparison on this Mac only.

## Ten trials with 4,096 input tokens

Each row used a separate server, a warmup, then three measured requests. All requests used the same synthetic order rows, 192 output tokens, greedy decoding, an 18,432-token context, Flash Attention, FP16 KV storage, a CPU-mapped embedding table and no prompt reuse. The server timed throughput. The local streaming client measured first token and total time. Each column reports a median. Model loading and warmup are excluded.

| Round | Profile | Prompt tok/s | First token | Generation tok/s | Total | Exact outputs |
|---|---|---:|---:|---:|---:|---:|
| Start | `plain` | 589.15 | 6.95 s | 36.93 | 12.13 s | 3/3 |
| 1 | `nocp` | 592.74 | 6.91 s | 36.39 | 12.13 s | 0/3 |
| 2 | `ub1024` | 605.70 | 6.76 s | 35.96 | 12.08 s | 3/3 |
| 3 | `ub1024+nocp` | 607.87 | 6.74 s | 35.85 | 12.07 s | 0/3 |
| 4 | `ub2048+nocp` | 570.58 | 7.18 s | 36.02 | 12.48 s | 0/3 |
| 5 | `b4096+ub1024+nocp` | 596.13 | 6.87 s | 35.97 | 12.18 s | 0/3 |
| 6 | `tb8` | 586.05 | 6.99 s | 36.20 | 12.28 s | 3/3 |
| 7 | `greedy` | 580.86 | 7.05 s | 35.55 | 12.43 s | 3/3 |
| 8 | `greedy+backend` | 585.71 | 6.99 s | 36.68 | 12.20 s | 3/3 |
| 9 | `mtp1` | 537.62 | 7.62 s | 46.71 | 11.69 s | 3/3 |
| 10 | `mtp2+adaptive` | 538.12 | 7.61 s | 54.46 | 11.12 s | 3/3 |
| End | `recheck` | 587.70 | 6.97 s | 36.61 | 12.23 s | 3/3 |

[Raw measurements and selection](../evidence/qwen4/iq4-fresh-4k.json) include the generated token ID and text hashes. Both must match the plain reference. The selection uses the faster of the two controls by summed median latency. It requires three repeats, at least 3% less summed time, no individual case over 5% slower, and accepted drafts when using speculation. These thresholds screen out small gains. They do not establish statistical significance.

The prefill review identified two 63 MiB checkpoint writes per request. Disabling them also changed where llama.cpp split the prompt. All four configurations without checkpoints changed the generated tokens. Increasing the microbatch to 1,024 with checkpoints kept the output intact and saved 0.19 seconds to first token. The total improvement was under 1%. Eight CPU threads for prompt processing and simpler sampling also fell short.

The generation review identified the model's built-in multi-token prediction head. It proposes tokens that the main model checks. Round 10 allowed up to two draft tokens with a minimum draft probability setting of 0.5. The server accepted 122 of 127 proposed tokens per request. It took longer to process the input, but saved about 1.67 seconds after the first token.

## Different questions

Both drafting modes reproduced every generated ID across [nine short chat trials per mode](../evidence/qwen4/iq4-chat.json). Each task used the chat template, a fixed 192-token output budget with EOS ignored, and three runs in rotating order. The plain control at the end was faster in aggregate. These times include input processing.

| Task | Plain | One draft token | Up to two draft tokens |
|---|---:|---:|---:|
| Round-trip speed reasoning | 5.34 s | 4.44 s | 4.31 s |
| Python LRU cache | 5.32 s | 4.56 s | 4.65 s |
| Creative writing | 5.32 s | 4.82 s | 4.65 s |
| Sum of unrounded medians | 15.99 s | 13.82 s | 13.61 s |

The two-token setting reduced total time by **14.9%** on these three tasks. The one-token setting won on programming. Exact matches on this small set cannot guarantee unchanged answers on new inputs. The [earlier IQ1 run](QWEN4_TUNING.md) already showed that changing quantization can change whether drafting passes the exact-output test.

## Fresh 16,384-token requests

**Keep plain decoding for this workload.** Adaptive drafting took 3.11 seconds longer to reach the first token and recovered only about 1.56 seconds during generation. The two plain controls agreed within 0.11 seconds. [All measured 16K outputs](../evidence/qwen4/iq4-fresh-16k.json) matched token for token, including both draft settings.

| Profile | Prompt tok/s | First token | Generation tok/s | Total |
|---|---:|---:|---:|---:|
| Plain, initial | 462.08 | 35.46 s | 35.33 | 40.87 s |
| Up to two draft tokens | 425.79 | 38.48 s | 49.84 | 42.31 s |
| One draft token | 424.32 | 38.62 s | 44.34 | 42.94 s |
| Plain, final | 463.16 | 35.38 s | 35.41 | 40.77 s |

The faster generation rate alone would have led to the wrong setting here. The best setting depends on input length, answer length and how often the model accepts draft tokens. No fixed input-length cutoff or automatic change to model defaults follows from two prompt sizes.

## Reuse across different questions

The separate [paired follow-up test](../evidence/qwen4/iq4-followups.json) changed only the question at the end of the order data. A fresh request primed the server. Each of three different questions ran once with prefix reuse, then once from scratch. The previous question always differed. All six reuse attempts hit the cache, but **only four of six outputs matched**. The scorer reports no verified speedup.

| Input range | Median fresh | Median reused | Exact pairs |
|---|---:|---:|---:|
| 4,095–4,096 | 12.90 s | 6.69 s | 2/3 |
| 16,383–16,384 | 40.82 s | 6.79 s | 2/3 |

Both mismatches occurred on the original question after a one-token-shorter question. The server restored 3,579 or 15,867 tokens, one fewer than on the other two attempts at that length. This is a clue about checkpoint boundaries. It does not prove causality. These measurements concern a shared prefix inside a single user message. The earlier [trusted system message experiment](QWEN4_TUNING.md) used different message boundaries, weights and inputs.

## Try it on your own Mac

Use the [verified weights and b13044 server](QWEN4_BENCHMARK.md#running-the-4k-and-16k-test). Set `model` to the path of the first shard and `server` to the llama-server executable. For an interactive workload, put a trusted system message in `instructions.txt` and run the following command from the repository root. Omit `--mtp-adaptive` to run the same question with plain decoding.

```sh
python3 -B -m validation.gguf.document --model "$model" --server "$server" \
    --cpu-ple --context 18432 --instructions instructions.txt --mtp-adaptive \
    --tokens 512 'Explain how to design a cache for frequently requested files.'
```

To repeat the ten experiments, use a new output directory and run profiles sequentially. The [GGUF guide](../validation/gguf/README.md#tune-a-fresh-request) explains the flags and selection rules. The CLI checks the same token counts and exact outputs on each machine, so the recommended settings can differ.

```sh
set -e
dir=.cache/qwen4-tuning
run_orders() {
    python3 -B -m validation.gguf.orders --model "$model" --server "$server" --cpu-ple "$@"
}
for p in plain nocp ub1024 ub1024+nocp ub2048+nocp b4096+ub1024+nocp tb8 \
         greedy greedy+backend mtp1 mtp2+adaptive recheck; do
    run_orders --profile "$p" --lengths 4096 --out "$dir/fresh/$p.json"
done
python3 -B -m validation.gguf.order_trials "$dir"/fresh/*.json
python3 -B -m validation.gguf.benchmark --model "$model" --server "$server" \
    --cpu-ple --chat --context 18432 --length 4096 --tokens 192 --repeats 3 \
    --out "$dir/chat" plain mtp2+adaptive mtp1 recheck
python3 -B -m validation.gguf.compare "$dir/chat"
for p in plain mtp2+adaptive mtp1 recheck; do
    run_orders --profile "$p" --lengths 16384 --out "$dir/long/$p.json"
done
python3 -B -m validation.gguf.order_trials "$dir"/long/*.json
run_orders --followups --repeats 1 --out "$dir/followups.json"
python3 -B -m validation.gguf.order_trials "$dir/followups.json"
```
