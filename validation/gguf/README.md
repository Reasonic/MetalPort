# Testing a local GGUF model on Metal

For the installed commands and the Python API, start with [Qwen4 on the MetalPort GGUF backend](../../docs/QWEN4_METALPORT.md). The historical validation commands below still work from the repository root.

[Recurrent replay on M5](../../docs/QWEN4_REPLAY.md) · [Reproduce kernel checks](#replay-and-layout-checks) · [Measurements on M5](../../docs/QWEN4_TUNING.md) · [Baseline and file hashes](../../docs/QWEN4_BENCHMARK.md#reproduction)

The [joint Q5 and attention experiment](../../docs/QWEN4_JOINT.md) measured 888 tokens/s at 16K and 887 at 32K. The small changes went in opposite directions across prompts.

The [Q8 projection and sparse attention experiment](../../docs/QWEN4_LOCALITY.md) measured **876 prompt tokens/s at 16K** and **866 at 32K**. All 32 responses matched. The faster build varied by run order, so the new kernels remain opt-in.

The [expert staging experiment](../../docs/QWEN4_STAGING.md) reached **898 prompt tokens/s at 16K** and **871 at 32K** on the base M5. See the trace, output checks and paired benchmark instructions. The controls varied substantially between sessions.

The [packed sparse attention experiment](../../docs/QWEN4_SPARSE.md) reached **894 tokens/s at 16K** and **868 tokens/s at 32K** on the base M5. Across both run orders the medians improved by 0.6% and 1.3% over the dense tile build. All 32 responses matched the reference. The 16K result depended on run order, so this remains opt-in.

The [dense tile experiment](../../docs/QWEN4_TILES.md) reached **880 tokens/s at 16K** and **850 tokens/s at 32K** on the base M5. The same-session gains over the paired expert build were 0.7% and 1.0%. The report includes build instructions, raw timings and output checks.

To compare a Mac with published RTX 4090 and 5090 results, follow the [Qwen4 UD-IQ4_XS benchmark instructions](../../docs/QWEN4_BENCHMARK.md#running-the-4k-and-16k-test). That test uses b13044 and measures the first token, prompt processing, generation and total response time.

For fresh long prompts, try the [fused Metal build](../../docs/QWEN4_FUSION.md). On M5, Qwen4-35B-A3B read 16K tokens at **848 tokens/s** and 32K tokens at **810 tokens/s**. That’s 8.4% and 6.3% faster than the [previous projection build](../../docs/QWEN4_PROJECTIONS.md) in paired tests with identical generated tokens. The guide includes kernel checks and a benchmark for your own code files.

The [matrix multiplication follow-up](../../docs/QWEN4_MATRIX.md) reduced the time for the large Q5_K projection by **8.1%**. Full-prompt medians improved by 0.8–1.4% with overlapping results, so the new kernels remain experimental.

The [paired expert experiment](../../docs/QWEN4_EXPERT_PAIR.md) reached **866 tokens/s at 16K** and **839 tokens/s at 32K** on M5. Sharing expert routing and fusing SwiGLU improved prompt throughput by 1.7% and 2.1% over that matrix build. Both prompts produced identical token IDs. The report includes commands to build and compare both versions.

For multiple questions about one document, try [aligned prefix reuse](../../docs/QWEN4_20_ROUNDS.md#using-the-settings). It preserved all nine measured answers across three groups on the M5. The [20-round report](../../docs/QWEN4_20_ROUNDS.md) includes the setup time, rejected configurations and reproduction commands.

The [next 30 rounds](../../docs/QWEN4_30_ROUNDS.md) introduce `--chain` in `validation.gguf.aligned`. It can use the checkpoint created by the first question. See the [usage example](../../docs/QWEN4_30_ROUNDS.md#run-the-new-cache-strategy) for `--microbatch 256` and `--verify`. The latter checks each answer independently and costs extra time.

These Python 3.11+ utilities use the standard library and a separately downloaded llama.cpp server. Use [b13044](https://github.com/ggml-org/llama.cpp/releases/tag/b13044) for the orders benchmark and [b13005](https://github.com/ggml-org/llama.cpp/releases/tag/b13005) for the earlier IQ1 and IQ2 tests. Run from the project root. No packages are installed. They start a temporary authenticated loopback server with one slot, offline mode and the web UI disabled. Use a trusted binary and model. The runner shuts down after each configuration. Model data stays on the machine.

## Tune a fresh request

Set `server` to the path of the b13044 llama-server binary and `model` to the first verified UD-IQ4_XS shard. Use a new directory for each test. Start with the default settings and run an identical control again at the end. The following example tests two changes. Omit `--cpu-ple` for models without a per-layer embedding table.

```sh
dir=.cache/my-order-tests
mkdir -p "$dir"
for profile in plain nocp ub1024 recheck; do
    python3 -B -m validation.gguf.orders --server "$server" --model "$model" \
        --cpu-ple --profile "$profile" --lengths 4096 --out "$dir/$profile.json" || break
done
python3 -B -m validation.gguf.order_trials "$dir"/*.json
```

The report checks both generated token IDs and text against the plain control. It applies the same latency and repeat thresholds as the other GGUF trials below. Use identical lengths for all profiles. Omit `--lengths 4096` to include the longer 16K prompt. The runner stops on early end-of-sequence, truncated output, invalid draft counts or unintended prompt reuse. Use one verified model snapshot throughout. The comparator checks the model filename and server executable hash. It does not hash the weight shards.

Profiles can be combined with `+`. `nocp` disables context checkpoints and the RAM prompt cache for fresh requests. `ub1024` and `ub2048` change the physical microbatch, `b4096` changes the logical batch, and `tb8` requests eight CPU threads for prompt processing. `greedy` limits sampling to the temperature stage at zero temperature, and `backend` requests experimental backend sampling. `mtp1` and `mtp2+adaptive` require a compatible prediction head. Verify the server log for hardware support.

Use `--followups` separately with `--profile plain` to pair three different questions over the same order data with fresh requests. Each pair starts with the slot left by a different question. Pass the single JSON file to `python3 -m validation.gguf.order_trials` for the paired report. It withholds the speed ratio if even one request misses the cache or changes the output. Keep this file outside the fresh comparison directory.

## Ask multiple independent questions

For short chat on the tested Qwen4 UD-IQ4_XS model, try `--mtp-adaptive` in place of `--reuse` below. It uses the model's built-in prediction head to propose up to two tokens at a time. For a fresh order analysis around 4K input tokens, try `--mtp-four` to use up to four draft tokens, minimum probability 0.25 and a microbatch of 1,024. See the [timings by workload](../../docs/QWEN4_20_ROUNDS.md). The runner accepts only one of `--reuse`, `--mtp`, `--mtp-adaptive` or `--mtp-four`. Speculative decoding can change greedy output on new inputs.

Put trusted, reusable instructions and reference material in a UTF-8 file. Keep the same system message for every request and put each new question in a separate user message. Each question is independent. The first request processes the full input. Later requests can reuse only the prefix that the server recognizes. Check `cache_n` in the JSON output to see how many tokens were reused. The command respects ordinary end-of-generation tokens.

```sh
server=.cache/qwen4-bench/llama-b13044/llama-server
model=/path/to/first-shard.gguf
python3 -m validation.gguf.document --server "$server" --model "$model" \
  --cpu-ple --instructions inventory.txt --reuse \
  'Which sites have the highest costs?' 'What should be audited next?'
```

Use `--cpu-ple` only for models whose per-layer embedding table should be CPU mapped, such as the tested Qwen4 GGUF. Omit it for SmolLM2. Only trusted material belongs in the system message. The command emits the final response, finish reason and timing counters. If a reasoning model reaches its limit before a visible answer, increase `--tokens` and ensure `--context` fits the prompt and answer. Omit `--reuse` to force a fresh computation. Changing cache boundaries may change floating-point results. Check representative prompts before adopting this for any new workload.

## Reproduce the experiments

Use a new working directory for each model or server build. The harness refuses to overwrite completed profiles. Do not mix weight revisions, even under the same filename. The scorer checks the server binary hash, model filename, settings, input hashes, generated lengths and control stability. The external model files must be verified separately.

```sh
set -e
dir=.cache/my-gguf-test
mkdir -p "$dir"
run_gguf_trial() {
    python3 -B -m validation.gguf.benchmark --server "$server" --model "$model" --cpu-ple "$@"
}
run_gguf_trial --out "$dir/raw" plain mtp1 mtp2 ngram ub1024
run_gguf_trial --out "$dir/chat" --chat plain mtp1 mtp3 ngram recheck
run_gguf_trial --out "$dir/raw-cache" --shared --length 2048 --tokens 64 plain
run_gguf_trial --out "$dir/raw" recheck
run_gguf_trial --out "$dir/raw-cache" --shared --length 2048 --tokens 64 checkpoint512
run_gguf_trial --out "$dir/document" --document --tokens 64 plain
python3 -B -m validation.gguf.compare "$dir/raw" --validate "$dir/chat" --save "$dir/decoding.json"
python3 -B -m validation.gguf.score_cache "$dir/document" "$dir/document.json"
python3 -B -m validation.gguf.score_cache "$dir/raw-cache" "$dir/raw-cache.json"
```

The raw test uses prose and code completions and a 4,096-token inventory prompt. The chat test uses the checkpoint template on three independent tasks. Each trial starts after a 32-token warmup. Each case runs three times in rotating order with 128 requested tokens, greedy sampling, no prompt reuse and EOS ignored for fixed-length comparisons. Model initialization, prompt evaluation, generation and client wall time are recorded separately. The server computes generation rate after the first token. Forced lengths are a speed test and do not assess answer quality.

The default microbatch is 512. The `ub` profiles adjust the physical batch size. `mtp1`, `mtp2` and `mtp3` require a checkpoint with a compatible built-in prediction head. `ngram` drafts up to six tokens from matching six-token spans. The comparator uses the faster plain control by summed per-case median latency. A candidate needs identical output hashes, three repeats per case, at least 3% less total time, no case more than 5% slower, and accepted drafts for speculative modes. These thresholds are conservative engineering choices. Only profiles passing every supplied suite can win. `selection` applies across suites, while `summary` describes the first suite alone. No global defaults change.

The shared-document tests use three distinct questions. Each cached request follows a different question and is paired with a fresh computation on exactly the same messages. The chat test repeats three times and uses token IDs from the server's log probability response. The raw-prefix diagnostic tests each suffix once. The separate checkpoint512 probe sets a 512-token logical batch and zero minimum checkpoint spacing. Stored results contain hashes and timings, not generated text. Server logs stay under the local working directory and can contain local paths.

For SmolLM2 use `--context 3072 --length 2048` with profiles `plain ub256 ngram ub1024 ngram+ub1024` for the raw comparison. The document tests used the same settings as Qwen4, excluding `--cpu-ple`. The unit tests run with `python3 -B -m unittest discover -s tests -p test_gguf_comparison.py`.

## Higher-precision transfer

For the second Qwen4 test, use the [UD-IQ2_XXS shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-IQ2_XXS) in a separate directory. Shard one has SHA-256 `a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b`. Shard two has the same digest as UD-IQ1_S. Set `model` to the new first shard, set `dir` to a fresh output location and use the shell function above.

```sh
run_gguf_trial --out "$dir/chat" --chat plain mtp1
run_gguf_trial --out "$dir/raw" plain mtp1
run_gguf_trial --out "$dir/document" --document --tokens 64 plain
python3 -B -m validation.gguf.compare "$dir/raw" --validate "$dir/chat" --save "$dir/decoding.json"
python3 -B -m validation.gguf.score_cache "$dir/document" "$dir/document.json"
```

The document command accepts `--mtp` as a separate opt-in for one-token speculative decoding. The model must have its own compatible prediction head. This is a different optimization from `--reuse`. Test the exact model and prompts first. The command keeps the modes separate because the combination was not evaluated.

## Replay and layout checks

Use the [GGUF setup](../../docs/QWEN4_METALPORT.md#build-once) and run these from the repository root. Set `q35` to [Qwen3.5-0.8B Q8_0](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0). Each build needs a new directory. The diagnostic variants stay outside the installed backend.

```sh
work=$(mktemp -d)
python -m validation.gguf.build_replay --source "$src" --release "$release" --out "$work/replay"
python -m validation.gguf.screen_schedules replay "$work/replay" "$work/replay.json"
for trial in bulk reorder; do
  python -m "validation.gguf.build_$trial" --source "$src" --release "$release" --out "$work/$trial"
  python -m validation.gguf.screen_schedules "$trial" "$work/$trial" "$work/$trial.json" --rounds 2
done

python -m validation.gguf.transfer_dense "$q35" "$release" "$work/replay" "$work/q35.json" packed parallel
python -m validation.gguf.build_replay_context "$src" "$work/replay/packed" "$work/context"
python -m validation.gguf.transfer_dense "$q35" "$release" "$work/context" "$work/context.json" packed parallel --require-replay
```

The layout reports record changed tensors under `failures`. The experimental early cast is expected to fail. The validation-only context build requests three rollback slots on both modified backends. This exercises recurrent state handling with one model while keeping the stock control unchanged.
