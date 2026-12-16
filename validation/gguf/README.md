# Testing a local GGUF model on Metal

[Measurements on M5](../../docs/QWEN4_TUNING.md) · [Baseline and file hashes](../../docs/QWEN4_BENCHMARK.md#reproduction)

These Python 3.11+ utilities use the standard library and a separately downloaded [llama.cpp b13005](https://github.com/ggml-org/llama.cpp/releases/tag/b13005) server. Run from the project root. No packages are installed. They start a temporary authenticated loopback server with one slot, offline mode and the web UI disabled. Use a trusted binary and model. The runner shuts down after each configuration. Model data stays on the machine.

## Ask multiple independent questions

Put trusted, reusable instructions and reference material in a UTF-8 file. Keep the same system message for every request and put each new question in a separate user message. Each question is independent. The first request processes the full input. Later requests can reuse only the prefix that the server recognizes. Check `cache_n` in the JSON output to see how many tokens were reused. The command respects ordinary end-of-generation tokens.

```sh
server=.cache/qwen4-bench/llama-b13005/llama-server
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
