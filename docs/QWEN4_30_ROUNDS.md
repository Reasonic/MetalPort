# Qwen4 on M5, rounds 31–60

**For multiple questions about one document, try `--chain`.** Three 16K order-analysis requests finished in 54.64 seconds including the first read. Independent requests took 122.60 seconds, and the previous aligned cache took 56.97 seconds. At 4K, adding `--microbatch 256` reduced the three-question total from 27.40 to 24.93 seconds compared with the previous aligned cache.

These tests use the same [verified UD-IQ4_XS weights and llama.cpp b13044 release](QWEN4_BENCHMARK.md#running-the-4k-and-16k-test) on the 10-core M5 with 32 GB of unified memory as the [previous 20 rounds](QWEN4_20_ROUNDS.md). They measure local Metal inference. All requests use one server slot, a context of 18,432 tokens, greedy sampling, Flash Attention and a CPU-mapped per-layer embedding table. Comparisons use identical input token IDs within each case. The streamed order tests check both output text and all 192 generated token IDs.

## Rounds 31–36. Metal mixture-of-experts routing

The [experimental Metal code](../validation/gguf/route.metal) changes the step that groups token assignments by expert. The original b13044 kernel scans the assignments separately for every expert. The experimental version counts assignments in shared memory and uses atomic increments to place each input row in the chosen expert's range. The order of independent rows may vary. Each row retains its original token and slot index. The code leaves expert weights and model arithmetic unchanged.

We also varied how the kernel calculates offsets, the order of threadgroups in the matrix multiplication, and the number of rows per tile. The smaller tiles use a matching bound for the descriptor buffer and dispatch grid. The [GPU tests](../tests/test_gguf_route.py) cover 54 combinations across three map implementations, six shapes and three routing patterns. They compare assignment multisets to a CPU reference, including skipped and duplicate assignments, padded input strides and guard values around outputs.

Each variant ran one warmup and three measured 4,096-token requests. The two control pairs used the official Metal library and a local rebuild of the unmodified Metal library. The server executable and the other libraries came from the same release. The [raw measurements](../evidence/qwen4/iq4-metal-routes.json) include a SHA-256 digest for each Metal library. Server startup, loading and warmup are excluded.

| Round | Implementation | Input tok/s | Total (s) | Exact |
|---|---|---:|---:|---:|
| Control | Official, first | 591.08 | 12.141 | 3/3 |
| Control | Local rebuild, first | 583.92 | 12.281 | 3/3 |
| 31 | Histogram, serial offsets | 584.06 | 12.315 | 3/3 |
| 32 | Histogram, parallel offsets | 590.20 | 12.217 | 3/3 |
| 33 | Serial offsets, swapped grid axes | 574.91 | 12.411 | 3/3 |
| 34 | Parallel offsets, swapped grid axes | 575.04 | 12.443 | 3/3 |
| 35 | 16-row tiles | 545.93 | 12.794 | 3/3 |
| 36 | 16-row tiles, swapped grid axes | 549.75 | 12.762 | 3/3 |
| Control | Local rebuild, final | 588.20 | 12.265 | 3/3 |
| Control | Official, final | 585.52 | 12.265 | 3/3 |

**Keep the official backend.** The parallel scan finished within the spread of control times. Smaller tiles made prompt processing slower. These are end-to-end measurements and do not tell us how many milliseconds the routing kernel alone saved or cost. The experimental libraries stay separate from normal inference.

## Rounds 37–52. Fresh 4K prompts

The [4K results](../evidence/qwen4/iq4-60-4k.json) use the official backend. Each row is the median of three requests after a warmup. Each configuration reproduced all three greedy responses. The numbered profiles are new trials. The two plain runs, the previous input batch setting and the previous drafting winner are controls.

| Round | Profile | Input tok/s | First token (s) | Generation tok/s | Total (s) |
|---|---|---:|---:|---:|---:|
| Control | `plain` | 587.643 | 6.971 | 36.260 | 12.239 |
| Control | `ub768` | 593.990 | 6.897 | 35.867 | 12.222 |
| Control | `ub1024+mtp4+p25` | 551.423 | 7.429 | 62.750 | 10.473 |
| 37 | `ub640` | 589.242 | 6.952 | 36.242 | 12.226 |
| 38 | `ub832` | 595.462 | 6.880 | 36.275 | 12.144 |
| 39 | `ub896` | 600.997 | 6.813 | 35.951 | 12.131 |
| 40 | `ub1152` | 601.857 | 6.807 | 36.314 | 12.069 |
| 41 | `b1536+ub768` | 601.485 | 6.811 | 36.282 | 12.075 |
| 42 | `b1792+ub896` | 610.180 | 6.714 | 36.140 | 12.004 |
| 43 | `b2304+ub768` | 599.548 | 6.833 | 36.086 | 12.118 |
| 44 | `b3072+ub1024` | 610.992 | 6.705 | 36.473 | 11.960 |
| 45 | `b3072+ub1024+mtp4+p25` | 551.629 | 7.426 | 62.537 | 10.525 |
| 46 | `b1792+ub896+mtp4+p25` | 539.666 | 7.591 | 61.111 | 10.717 |
| 47 | `ub1024+mtp4+p10` | 551.313 | 7.431 | 62.700 | 10.470 |
| 48 | `ub1024+mtp5+p25` | 552.521 | 7.415 | 63.674 | 10.403 |
| 49 | `ub1024+mtp5+p35` | 545.896 | 7.507 | 62.877 | 10.594 |
| 50 | `ub1024+mtp6+p25` | 551.277 | 7.431 | 61.047 | 10.577 |
| 51 | `b3072+ub1024+mtp5+p25` | 552.629 | 7.413 | 63.500 | 10.421 |
| 52 | `b3072+ub1024+mtp6+p35` | 549.701 | 7.452 | 61.762 | 10.546 |
| Control | `recheck` | 586.888 | 6.981 | 35.882 | 12.336 |

The `b` number sets the maximum logical batch, and `ub` sets the physical microbatch. The default sizes were 2,048 and 512. The `mtp` number limits how many tokens the prediction head proposes at a time. The `p` value is the minimum probability as a percentage.

Round 44 processed the input fastest. It saved about 0.27 seconds before the first token. Round 48 had the shortest full response. It accepted 153 of 185 draft tokens per request. Its 10.403 seconds beat plain decoding by 15.0%, but saved only 0.070 seconds (0.7%) against the previous four-token setting. That difference is smaller than the 0.098-second spread between the two plain controls. We kept the existing four-token option.

### Longer fresh requests

The [16K follow-up](../evidence/qwen4/iq4-60-16k.json) repeated the fastest input and fastest overall settings against two plain controls. Both matched every token on all three measured requests. We kept plain decoding as the recommendation for this workload. Round 44 saved 2.4% against the faster plain control, below the 3% selection threshold. Round 48 spent longer on the prompt than it saved during generation.

| Profile | Input tok/s | First token (s) | Generation tok/s | Total (s) |
|---|---:|---:|---:|---:|
| Plain, initial | 462.18 | 35.45 | 35.04 | 40.93 |
| Round 44, larger batch | 478.40 | 34.25 | 35.33 | 39.63 |
| Round 48, five draft tokens | 431.39 | 37.99 | 50.08 | 41.80 |
| Plain, final | 465.41 | 35.21 | 35.59 | 40.60 |

### Short chat prompts

The [chat transfer check](../evidence/qwen4/iq4-60-chat.json) repeated reasoning, coding and creative writing three times each. Both drafting profiles reproduced all nine token sequences. The previous two-token setting had the lowest sum of per-task median times, 13.37 seconds. Round 48 took 16.00 seconds and the faster plain control took 16.03 seconds. The five-token profile was particularly slow on writing, taking 5.99 seconds compared with 5.30 seconds for plain decoding. Keep `--mtp-adaptive` for this chat workload.

## Rounds 53–60. Repeated questions

The [same three independent 4K questions](../evidence/qwen4/iq4-60-reuse.json) ran once per configuration. Wall time includes the first answer, any preparation calls and retries. The follow-up column is the median of the second and third requests. The original aligned approach prepares a checkpoint using a separate short completion before each request. The new chain mode tries to reuse the checkpoint created by the first real answer.

| Round | Configuration | Follow-up (s) | Total (s) | Exact |
|---|---|---:|---:|---:|
| Control | Fresh each time | — | 37.13 | 3/3 |
| Control | `micro` | 7.48 | 27.40 | 3/3 |
| 53 | `ub128` | 6.21 | 27.33 | 3/3 |
| 54 | `ub256` | 6.58 | 26.42 | 3/3 |
| 55 | `ub768` | 7.84 | 27.93 | 3/3 |
| 56 | `mtp1` | 6.47 | 24.98 | 2/3 |
| 57 | `mtp2+p75` | 6.25 | 24.28 | 2/3 |
| 58 | `chain` | 6.42 | 25.17 | 3/3 |
| 59 | `chain+ub256` | 5.93 | 24.93 | 3/3 |
| 60 | `chain+mtp1` | 5.35 | 22.61 | 2/3 |

The 256-token chain saved 9.0% against the previous 27.40-second aligned control and 32.9% against fresh evaluation. It restored 3,836 tokens on each follow-up. We excluded all three drafting combinations that changed an answer, including the fastest time in the table.

The [16K retest](../evidence/qwen4/iq4-60-long-reuse.json) favored the 512-token chain for three questions. It restored 15,868 tokens per follow-up. The 256-token chain restored 16,124 tokens but paid more for its first prefill. All outputs matched.

| 16K configuration | First request (s) | Follow-up (s) | Total (s) |
|---|---:|---:|---:|
| Fresh | 40.67 | 40.96 | 122.60 |
| Previous aligned control | 40.91 | 8.03 | 56.97 |
| Chain, 512 | 40.91 | 6.86 | 54.64 |
| Chain, 256 | 43.84 | 6.16 | 56.16 |

### Transfer to different content

The [new service-log test](../evidence/qwen4/iq4-60-events.json) asked for an incident report, a Python parser and an alerting strategy. Each group had the same three complete user messages. Fresh requests took 33.45 seconds in total. The prior aligned cache took 25.69 seconds. The new 512-token and 256-token chains took 23.82 and 23.49 seconds, respectively. Both matched every answer. Across 4K orders, 16K orders and these logs, each of the two chain settings matched **9 of 9** reference sequences. Each group ran once per mode, so small differences in the rankings could change with run order and thermals. These checks cover one model and quantization.

### Run the new cache strategy

Use the [b13044 release and weights](QWEN4_BENCHMARK.md#running-the-4k-and-16k-test) and set `server` to the executable and `model` to the first shard. Put all questions in their intended order. The document stays in the user message. With `--chain`, the first full answer can leave a usable checkpoint for the second question. This path requires that the first prompt be at least as long as the others and that the common prefix cover the checkpoint. Otherwise the runner tries the previous aligned strategy or computes independent answers. The runner preserves order and falls back to fresh computation after an unexpected restored length.

```sh
python3 -B -m validation.gguf.aligned --model "$model" --server "$server" \
    --cpu-ple --document service.log --chain --context 18432 --tokens 512 \
    'Explain the incident, the timeline and what evidence is missing.' \
    'Write a parser for these logs.' 'Suggest alert thresholds.'
```

For faster follow-ups try `--microbatch 256`. Add `--verify` for new workloads. It reruns each question independently with the same microbatch after the optimized group completes, checks the generated IDs and text, and substitutes the independently computed answer on a mismatch. This additional computation is excluded from reported reuse latency. A fresh run can produce a different sequence when the microbatch, model, build or prompt changes.

## Reproduce the trials

The experimental Metal build is optional. Using a clean copy of the [b13044 source](https://github.com/ggml-org/llama.cpp/tree/b13044), set `source_dir` to its root and `release` to the directory containing the official ARM64 binaries. The [builder](../validation/gguf/build_moe.py) needs macOS command line tools, CMake and Ninja. It verifies the source files it changes and builds only the Metal backend in an isolated copy. Use a new output directory each time. Run from the MetalPort root.

```sh
set -e
dir=.cache/iq4-60-local
server="$release/llama-server"
python3 -B -m validation.gguf.build_moe --source "$source_dir" --release "$release" --out "$dir/kernels"
for p in release stock hist scan local scan-local half half-local stock2 release2; do
    case "$p" in
        release|release2) exe="$server" ;;
        stock2) exe="$dir/kernels/stock/llama-server" ;;
        *) exe="$dir/kernels/$p/llama-server" ;;
    esac
    python3 -B -m validation.gguf.orders --server "$exe" --model "$model" --cpu-ple \
        --lengths 4096 --out "$dir/routes/$p.json"
done
python3 -B -m validation.gguf.route_trials "$dir/routes" "$dir/routes.json"
```

All remaining trials use the official server. Keep the same verified model files and use a fresh directory for results.

```sh
run_gguf() {
    module=$1
    shift
    python3 -B -m "validation.gguf.$module" --server "$server" --model "$model" --cpu-ple "$@"
}
for p in plain ub768 ub1024+mtp4+p25 ub640 ub832 ub896 ub1152 b1536+ub768 \
         b1792+ub896 b2304+ub768 b3072+ub1024 b3072+ub1024+mtp4+p25 b1792+ub896+mtp4+p25 \
         ub1024+mtp4+p10 ub1024+mtp5+p25 ub1024+mtp5+p35 ub1024+mtp6+p25 \
         b3072+ub1024+mtp5+p25 b3072+ub1024+mtp6+p35 recheck; do
    run_gguf orders --lengths 4096 --profile "$p" --out "$dir/fresh/$p.json"
done
python3 -B -m validation.gguf.order_trials "$dir"/fresh/*.json
run_gguf aligned_trials --case 4096 --out "$dir/reuse.json" micro ub128 ub256 ub768 \
    mtp1 mtp2+p75 chain chain+ub256 chain+mtp1
for group in 16384 events; do
    run_gguf aligned_trials --case "$group" --out "$dir/group-$group.json" micro chain chain+ub256
done
for p in plain b3072+ub1024 ub1024+mtp5+p25 recheck; do
    run_gguf orders --lengths 16384 --profile "$p" --out "$dir/long/$p.json"
done
python3 -B -m validation.gguf.order_trials "$dir"/long/*.json
run_gguf benchmark --chat --context 18432 --tokens 192 --repeats 3 \
    --out "$dir/chat" plain mtp2+adaptive ub1024+mtp5+p25 recheck
python3 -B -m validation.gguf.compare "$dir/chat"
```
