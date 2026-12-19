# Qwen4 on M5, 20 more optimization trials

The [next 30 trials](QWEN4_30_ROUNDS.md) test alternative Metal routing kernels, additional batch settings and reuse of the first answer's checkpoint.

The fastest fresh 4K request finished in **10.52 seconds**. That was 6.1% less time than the [previous winner](QWEN4_IQ4_TUNING.md) and 14.6% less than plain decoding, measured again in this session. A separate change to prefix reuse fixed the previously observed output mismatch on the three 4K questions.

These are local llama.cpp Metal tests on a 10-core Apple M5 with 32 GB unified memory, 18 December 2026. We kept the [same two UD-IQ4_XS shards and b13044 server](QWEN4_BENCHMARK.md#running-the-4k-and-16k-test), including the same SHA-256 digests, 18,432-token context, lazy CPU mapping of per-layer embeddings and Flash Attention. No MetalPort translation or custom inference kernel ran. All comparisons below use the same weights on the same machine.

## Rounds 1–4. Three questions about one document

The [previous test](../evidence/qwen4/iq4-followups.json) reused a checkpoint selected relative to the end of the last prompt. Two of three answers matched fresh decoding at each length. The first question after a shorter one changed at both lengths.

The [new runner](../validation/gguf/aligned.py) compares token IDs across all rendered prompts. It chooses a shared prefix ending on a whole microbatch boundary before the earliest question-specific split. Before each question it sends a separate, disposable request that ends four tokens after that boundary. Its tail deliberately differs from the real prompt so the server must rewind. This uses the [checkpoint offsets in b13044](https://github.com/ggml-org/llama.cpp/blob/b13044/tools/server/server-context.cpp#L4485-L4503). The actual question always uses its full original token array. An unexpected restored length triggers a fresh computation.

The table times the complete three-question group, including the first prefill, checkpoint preparation and any retries. Each variant ran once against the same three independently computed answers. Each question produced 192 tokens. A mismatched ID or text digest disqualifies the result. A cache hit alone cannot establish equivalence.

| Round | Checkpoint strategy | Reused prefix | Three answers | Exact | Speed ratio |
|---|---|---:|---:|---:|---:|
| Control | Fresh each time | 0 | 36.66 s | 3/3 | 1.00× |
| 1 | 512-token microbatch | 3,072 | 27.15 s | 3/3 | 1.35× |
| 2 | 2,048-token logical batch | 2,048 | 31.00 s | 3/3 | 1.18× |
| 3 | 1,024-token microbatch | 2,048 | 30.85 s | 3/3 | 1.19× |
| 4 | Round 1 plus two-token drafting | 3,072 | 24.03 s | 2/3 | Excluded |

[The three 4K input hashes](../evidence/qwen4/iq4-groups-4k.json) match the earlier test, including the 4,095-token second question. Round 4 changed the second answer. Round 1 took 12.33 seconds for the first question and a median 7.41 seconds for the two follow-ups.

### Retesting the mismatch on longer and different inputs

Round 1 matched **9/9 answers** across three groups. The first answer can be slower because preparation adds work. The savings come from reading the shared material once. Each group below has three distinct questions run once per mode. The table includes model computation, checkpoint preparation and local client request time. Server startup, warmup, rendering and tokenizing the inputs are excluded. These are small samples from one model.

| Group | Shared checkpoint | Fresh total | Reuse total | Follow-up median | Exact | Speed ratio |
|---|---:|---:|---:|---:|---:|---:|
| [4K orders](../evidence/qwen4/iq4-groups-4k.json) | 3,072 | 36.66 s | 27.15 s | 7.41 s | 3/3 | 1.35× |
| [16K orders](../evidence/qwen4/iq4-groups-16k.json) | 15,360 | 123.56 s | 59.35 s | 8.28 s | 3/3 | 2.08× |
| [Inventory](../evidence/qwen4/iq4-groups-inventory.json) | 3,072 | 36.19 s | 27.02 s | 7.33 s | 3/3 | 1.34× |

The longer order inputs were 16,384, 16,383 and 16,384 tokens. Both sets of order prompts and all fresh output hashes matched the corresponding earlier runs. Inventory used complete user messages of 3,882, 3,901 and 3,881 tokens, with different tasks and no fixed-length padding. The initial truncated inventory warmup ended early, so we used a separate complete question for that warmup. All measured requests generated the full 192 tokens.

## Rounds 5–20. Fresh 4,096-token input

Each profile used one warmup and three independent measured requests, with a 192-token greedy response and no prompt reuse. Each metric is a median. Both generated token IDs and output text matched the reference for all 48 measured candidate requests. The faster plain control sets the baseline. Server startup and warmup are outside the request timings.

| Round | Profile | Input tok/s | First token (s) | Output tok/s | Total (s) |
|---|---|---:|---:|---:|---:|
| Start | `plain` | 581.05 | 7.05 | 36.24 | 12.32 |
| Prior winner | `mtp2+adaptive` | 534.79 | 7.66 | 54.54 | 11.20 |
| 5 | `ub768` | 607.18 | 6.75 | 36.54 | 11.97 |
| 6 | `ub1536` | 584.73 | 7.01 | 36.61 | 12.23 |
| 7 | `ub2048` | 568.56 | 7.21 | 35.95 | 12.52 |
| 8 | `b4096+ub1024` | 605.33 | 6.77 | 36.04 | 12.09 |
| 9 | `ub1024+mtp2+adaptive` | 553.52 | 7.40 | 53.85 | 10.94 |
| 10 | `mtp2` | 529.81 | 7.74 | 52.79 | 11.37 |
| 11 | `mtp3` | 539.55 | 7.59 | 58.85 | 10.89 |
| 12 | `mtp3+adaptive` | 537.58 | 7.63 | 57.85 | 10.97 |
| 13 | `mtp4+adaptive` | 538.83 | 7.60 | 60.73 | 10.74 |
| 14 | `mtp6+adaptive` | 537.50 | 7.62 | 61.85 | 10.71 |
| 15 | `mtp8+adaptive` | 526.65 | 7.78 | 56.05 | 11.18 |
| 16 | `mtp4+p25` | 539.78 | 7.59 | 62.71 | 10.63 |
| 17 | `mtp4+p75` | 540.72 | 7.58 | 58.40 | 10.86 |
| 18 | `ub1024+mtp4+adaptive` | 549.82 | 7.45 | 60.57 | 10.62 |
| 19 | `ub1024+mtp6+adaptive` | 547.67 | 7.48 | 61.90 | 10.57 |
| 20 | `ub1024+mtp4+p25` | 549.56 | 7.45 | 62.34 | **10.52** |
| End | `recheck` | 584.19 | 7.01 | 36.03 | 12.31 |

The [fresh measurements](../evidence/qwen4/iq4-rounds-4k.json) show why the fastest generation alone can mislead. Round 16 generated 62.71 tokens/s but took longer to start. Round 20 used a 1,024-token physical microbatch and up to four draft tokens with the minimum probability set to 0.25. It accepted 148 of 172 drafted tokens per run. The 0.05-second difference between rounds 19 and 20 is small enough that the ranking could change on another run.

In profile names, `ub` sets the physical microbatch and `b` the logical batch. `mtp` sets the maximum number of draft tokens. The minimum probability settings for `p25`, `adaptive` and `p75` are 0.25, 0.5 and 0.75, respectively.

## Do the results transfer?

### Short chat prompts

The [chat trials](../evidence/qwen4/iq4-rounds-chat.json) used three tasks in rotating order, three repetitions per task and 192 output tokens including reasoning. The runner ignored EOS for fixed-length throughput. All three draft settings reproduced all nine reference sequences. Each row shows the sum of unrounded per-task medians.

| Setting | Reasoning | Python | Story | Total |
|---|---:|---:|---:|---:|
| Faster plain control | 5.35 s | 5.33 s | 5.33 s | 16.01 s |
| Previous two-token winner | 4.28 s | 4.64 s | 4.70 s | **13.62 s** |
| Round 19 | 4.61 s | 5.00 s | 5.00 s | 14.61 s |
| Round 20 | 4.67 s | 4.95 s | 5.55 s | 15.17 s |

The previous two-token setting was fastest for every chat task. Round 20 accepted 148 of 172 proposals on the order analysis, but only 348 of 837 on the three writing runs combined. This explains part of the extra work on the story. Exact output checks here cover these prompts and settings only.

### Fresh 16,384-token prompt

Use plain decoding for the tested 192-token answer. The [long-prompt results](../evidence/qwen4/iq4-rounds-16k.json) include the fastest 4K prompt-processing setting and the fastest complete 4K request. Both reproduced all 192 output tokens in each of three trials. Round 5 reduced median total time by 1.3% against the faster control, below the 3% selection threshold. Round 20 took 3.0% longer overall despite faster generation.

| Setting | Input tok/s | First token | Output tok/s | Total |
|---|---:|---:|---:|---:|
| Plain, initial | 462.64 | 35.42 s | 35.59 | 40.78 s |
| Round 5 | 473.95 | 34.57 s | 35.66 | 39.93 s |
| Round 20 | 430.90 | 38.03 s | 52.09 | 41.69 s |
| Plain, final | 466.69 | 35.11 s | 35.61 | 40.47 s |

## Using the settings

Set `server` to the b13044 llama-server executable and `model` to the verified first IQ4 shard. Run from the repository root. For three questions about the same local text file, the following command keeps the document in the user message. The output includes raw completion text, which may contain reasoning tokens. Omit `--reuse` to compute each answer independently.

```sh
python3 -B -m validation.gguf.aligned --model "$model" --server "$server" \
    --cpu-ple --context 18432 --tokens 512 --document orders.csv --reuse \
    'Describe unusual refunds.' 'Compare regions.' 'Suggest an audit plan.'
```

The runner needs all questions in advance and runs them in order through one private, local server slot. It falls back to independent requests for short or unrelated inputs. A different build, tokenizer, model or task can change the result even if the checkpoint counter is correct. Verify representative prompts before relying on reuse.

For fresh requests use the [document runner](../validation/gguf/README.md#ask-multiple-independent-questions) with trusted system instructions. It accepts `--mtp-four` for round 20 and `--mtp-adaptive` for two-token drafting. These are separate opt-in settings. Ordinary decoding remains the default.

## Reproduction

Use a new output directory. JSON files contain timings, input hashes, output hashes and counts. Server logs stay beside the output files. The following commands include both plain controls and the earlier 4K winner.

```sh
set -e
dir=.cache/iq4-reproduction
run_gguf() {
    module=$1
    shift
    python3 -B -m "validation.gguf.$module" --server "$server" --model "$model" --cpu-ple "$@"
}
run_gguf aligned_trials --case 4096 --out "$dir/groups4.json" micro logical ub1024 mtp2+adaptive
for p in plain mtp2+adaptive ub768 ub1536 ub2048 b4096+ub1024 ub1024+mtp2+adaptive \
         mtp2 mtp3 mtp3+adaptive mtp4+adaptive mtp6+adaptive mtp8+adaptive mtp4+p25 \
         mtp4+p75 ub1024+mtp4+adaptive ub1024+mtp6+adaptive ub1024+mtp4+p25 recheck; do
    run_gguf orders --lengths 4096 --profile "$p" --out "$dir/fresh/$p.json"
done
python3 -B -m validation.gguf.order_trials "$dir"/fresh/*.json
run_gguf benchmark --chat --length 4096 --context 18432 --tokens 192 --repeats 3 \
    --out "$dir/chat" plain mtp2+adaptive ub1024+mtp4+p25 ub1024+mtp6+adaptive recheck
python3 -B -m validation.gguf.compare "$dir/chat"
run_gguf aligned_trials --case 16384 --out "$dir/groups16.json" micro
run_gguf aligned_trials --case inventory --out "$dir/inventory.json" micro
for p in plain ub768 ub1024+mtp4+p25 recheck; do
    run_gguf orders --lengths 16384 --profile "$p" --out "$dir/long/$p.json"
done
python3 -B -m validation.gguf.order_trials "$dir"/long/*.json
```
