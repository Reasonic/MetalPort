# Testing a local GGUF model on Metal

For the installed commands and the Python API, start with [Qwen4 on the MetalPort GGUF backend](../../docs/QWEN4_METALPORT.md). The historical validation commands below still work from the repository root.

[Q5 layout search](../../docs/PROJECTION_SEARCH.md#reproduce) · [Shared projection experiments](../../docs/SHARED_PROJECTIONS.md#reproduce) · [Recurrent replay on M5](../../docs/QWEN4_REPLAY.md) · [Reproduce kernel checks](#replay-and-layout-checks) · [Measurements on M5](../../docs/QWEN4_TUNING.md) · [Baseline and file hashes](../../docs/QWEN4_BENCHMARK.md#reproduction)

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

## Check a finished build

Run this on each Mac before a release. It compares scores, tokens and text with llama.cpp, stops the engine on purpose to see whether the server recovers, and runs a small CUDA script. It takes one to three minutes and needs the GPU:

```sh
python -m validation.gguf.beta_check --backend "$backend" --model "$model" --out check.json --use-gpu
```

`--soak 30` keeps the server busy for half an hour. `--steps tokens` repeats one part. Without `--use-gpu` the command only prints its plan. `$backend` comes from `validation.gguf.build_modes`, see the [install guide](../../docs/BETA.md#install). [Results on an M2 and an M5](../../evidence/beta/README.md)

## Compare engines on one Mac

[compare_engines.py](compare_engines.py) asks MetalPort, llama.cpp, Splash and uzu the same questions, one engine at a time, in rotated order. It measures reading at about 1K, 4K and 12K tokens, writing code, JSON and a story, and one whole request. It has run on an M5 with [all four engines](../../docs/INFERENCE_COMPARISONS.md#muse-glimmer-15-30b).

1. Build MetalPort with the [install guide](../../docs/BETA.md#install). Get the models and the other engines yourself. The script downloads nothing. Uzu's server would load a missing model by itself, so start `mirai` once first, then set `uzu_downloaded` to `true`. Give uzu's model by its name. Version 0.7.6 could not load it from a folder of our own.
2. Write the setup file and put your paths in. An engine without its files is left out. Models run in the order of the file, Muse Glimmer first in the example.

   ```sh
   python -m validation.gguf.compare_engines --example > setup.json
   ```
3. On an M1, M3 or M4, check the scores first, plain and with the M2 kernels:

   ```sh
   python -m validation.gguf.beta_check --backend "$backend" --model "$model" --out plain.json --use-gpu
   MP_M2_UNIT=1 python -m validation.gguf.beta_check --backend "$backend" --model "$model" --out m2.json --use-gpu
   ```
4. Check the plan, then add `--use-gpu`. Connect the Mac to power, close other programs and leave it alone.

   ```sh
   python -m validation.gguf.compare_engines --setup setup.json --out engines.json
   python -m validation.gguf.compare_engines --setup setup.json --out engines.json --rounds 1 --use-gpu
   ```

One round shows whether everything works. The same command with `--rounds 3` adds the other two. A stopped run goes on where it was. `engines.md` gets the tables, with warnings if the Mac swapped or slowed down, if prompt lengths differ, or if an answer of exact mode is not llama.cpp's. The logs beside it hold paths, so keep them private.

**Read the tables with care.** Uzu uses its own weights. Splash and uzu always draft, so compare them with the drafting arms of MetalPort and llama.cpp. `splash-gpu` runs Splash without the Neural Engine, on Muse Glimmer only, and shows [how much that brings](../../docs/SPLASH_MUSE.md). Drafting speed depends on the text. `metalport-draft` is exact mode, which checks drafted tokens with the one-token kernels. On the M5 that brought 8.4 to 10 tokens/s, so use `metalport-fast` to compare drafting speed.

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

### Profile dense projections, attention and experts

The [component profiling guide](../../docs/COMPONENT_PROFILE.md#reproduce) covers the diagnostic builds, interval checks, uninstrumented comparison and independent shape tests. Profiling changes command-buffer scheduling. Use the separate regular builds for speed measurements.

See the [dense preprocessing experiments](../../docs/DENSE_PANELS.md#reproduce) for weight panels, repeated products and the experimental `q8-narrow` build. The `reuse8` benchmark library executes eight serial multiplies per eligible operation. Keep it out of inference runs.

### Joint expert schedules

See [joint expert scheduling](../../docs/JOINT_EXPERTS.md#reproduce) to build the optional `q6-q8-joint` backend, compare it with `q6-q8` one worker at a time and run the prompt and verification tensor screens.

### Target-only verification and short projections

This diagnostic uses the [b13044 build](../../docs/QWEN4_METALPORT.md#build-once) on Apple silicon. Set `root` to the build containing `source`, `packed` and `stock`, and `model` to the first model shard. Use a new output directory. The fixture generator writes IDs to local files. Share only the reports, which contain hashes and timings.

```sh
set -e
work=.cache/target-check
mkdir "$work"
python3 -m validation.gguf.verification_fixture "$root" "$model" "$work/packed"
python3 -m validation.gguf.verification_fixture "$root" "$model" "$work/stock" --variant stock
cmp "$work/packed/ids.txt" "$work/stock/ids.txt"
lib="$(cd "$root/packed" && pwd)"
clang++ -std=c++17 -O3 -I "$root/source/ggml/include" -I "$root/source/include" \
  validation/gguf/verify_blocks.cpp -L "$lib" -lllama -lggml -lggml-base -lggml-cpu \
  -Xlinker -rpath -Xlinker "$lib" -o "$work/probe"
sysctl vm.swapusage
"$work/probe" "$model" "$work/packed/ids.txt" 1 4 2 8 3 6 -2 -3 -4 -6 -8 4 \
  > "$work/blocks.jsonl" 2> "$work/blocks.log"
sysctl vm.swapusage
# Optional repeat once the GPU is otherwise idle. The first screen omitted it.
"$work/probe" "$model" "$work/packed/ids.txt" 6 8 8 6 \
  > "$work/repeat.jsonl" 2> "$work/repeat.log"
python3 -m validation.gguf.verify_blocks "$work" "$lib" "$work/report.json"
```

The two server controls generate answers. The C++ probe checks them against the same model through the b13044 library. A block of width W consumes one pending token and W−1 known guesses. A full hit yields W tokens including the new target prediction. Each trial starts with empty memory and the same rollback capacity. The first token comes from prefill. The remaining 191 tokens include the short final block. The probe checks every greedy decision against the recorded stream. It does not charge for a proposer. Timing includes dispatch, synchronization, full-vocabulary CPU selection and position checks. Synchronization includes waiting for GPU work. These phases cannot isolate kernel execution time.

Negative widths substitute a wrong guess at positions 1 through W−1 in successive blocks. The probe removes the rejected suffix, checks the committed position, and continues with the correct replacement pending. Any divergent decision disqualifies the width even if only the rejection test failed. Continuing with recorded tokens after divergence provides diagnostic information only. Equal subsequent IDs and cache positions do not prove bit-identical internal state.

For the isolated projection screen use the **original unmodified** b13044 source tree in `src`. Each mode has an independent library. The control and candidates use the same build process. All modes must reproduce the packed FP32 tensor hashes.

```sh
python3 -m validation.gguf.build_short_blocks --source "$src" --release "$root/stock" --out "$work/tiling"
python3 -m validation.gguf.screen_schedules short-blocks "$work/tiling" "$work/tiles.json" --rounds 4
```

The screen compares 8, 16 and 32 independent output rows per threadgroup on eligible Q5_K and Q8_0 operations with 2–8 input columns. It preserves the K split, weight format, activation precision and arithmetic order. Tensor shapes include full tiles and row tails, with widths 1 and 2,048 as controls. A faster isolated operation needs a complete model check before use.

### Replay long answers and audit projections

Keep the server log and `ids.txt.ends` next to the local fixture. The last 4,096 tokens of a 16K prompt are split around server checkpoints. Replacing that tail with a uniform batch can change an answer even at width one. Never pool results from different schedules.

```sh
python3 -m validation.gguf.verification_fixture "$root" "$model" "$work/orders" --count 1024
python3 -m validation.gguf.verification_fixture "$root" "$model" "$work/code" \
  --count 1024 --length 32768 --source "$src/ggml/src/ggml.c"
python3 -m validation.gguf.suffix_probe "$work/suffix.json" "$work/packed" "$work/orders" "$work/code"
for task in orders code; do
  watch=674
  if [ "$task" = code ]; then watch=382; fi
  for mode in direct four eight reject split; do
    case "$mode" in
      direct) width=1 ;;
      four) width=4 ;;
      eight) width=8 ;;
      reject|split) width=-8 ;;
    esac
    (
      unset MP_CLEAN_SPLIT
      if [ "$mode" = split ]; then export MP_CLEAN_SPLIT=1; fi
      MP_AUDIT_TOKEN="$watch" "$work/probe" "$model" "$work/$task/ids.txt" "$width"
    ) > "$work/$task-$mode.out" 2> "$work/$task-$mode.log" || exit 1
  done
  python3 -m validation.gguf.verify_state "$work/$task" "$work/$task-{mode}" "$watch" "$work/$task.json"
done
```

The audit writes the report and returns a nonzero status on a changed decision. Each invocation reserves the maximum requested width minus one rollback slots. A single width of one uses none. The split control submits just the accepted prefix at each simulated rejection. Its positions match the rejected arm, but the GPU may choose other kernels. Serialization includes backend history, so differing digests alone cannot diagnose incorrect state. Audit passes include serialization overhead and are excluded from timing.

Use fresh build directories for additional isolated checks.

```sh
for experiment in long_blocks decode_rows verify_candidate direct_math; do
  python3 -m "validation.gguf.build_$experiment" --source "$src" --release "$root/stock" --out "$work/$experiment"
done
python3 -m validation.gguf.screen_schedules long-blocks "$work/long_blocks" "$work/long.json"
python3 -m validation.gguf.screen_schedules decode-rows "$work/decode_rows" "$work/decode.json"
lib="$(cd "$work/direct_math/diagnostic" && pwd)"
clang++ -std=c++17 -O3 -DMP_DIRECT_MATH -I "$root/source/ggml/include" -I "$root/source/include" \
  validation/gguf/verify_blocks.cpp -L "$lib" -lllama -lggml -lggml-base -lggml-cpu -lggml-metal \
  -Xlinker -rpath -Xlinker "$lib" -o "$work/math"
for mask in 0 31; do
  MP_AUDIT_TOKEN=674 MP_DIRECT_MASK="$mask" "$work/math" "$model" "$work/orders/ids.txt" 8 \
    > "$work/math-$mask.out" 2> "$work/math-$mask.log"
done
```

The last binary has an isolated single-context debug switch. Mask zero retains replay with the usual short projections. Bits 1, 2, 4, 8 and 16 select the matrix-vector path for Q5_K, Q8_0, Q6_K, BF16 and FP32 respectively after prefill only. This leaves the prompt tail unchanged. Never install the diagnostic library.

### Check score equality and real MTP generation

```sh
python3 -m validation.gguf.build_shared_mv --source "$src" --release "$root/stock" --out "$work/share"
python3 -m validation.gguf.screen_schedules shared-mv "$work/share" "$work/columns.json" --rounds 4
python3 -m validation.gguf.build_exact_verify --source "$src" --release "$root/stock" --out "$work/server"
MP_TRACE_VERIFY=1 python3 -m validation.gguf.check_verified_mtp "$work/server/scalar" "$model" "$work/orders" "$work/orders-mtp.json" --depth 3
MP_TRACE_VERIFY=1 python3 -m validation.gguf.check_verified_mtp "$work/server/scalar" "$model" "$work/code" "$work/code-mtp.json" --depth 3
```

The scalar control uses the existing matrix-vector reduction independently for each verification column. The shared-weight experiment compares two or four columns per workgroup. Inspect the `failures` object before interpreting any timing. The broad pair and quad experiments changed Q5_K and Q6_K results on M5 and are excluded from the server build. Additional Q8-only variants are experimental. Keep the installed backend as the control.

To replicate the full-logit gate, link the ordinary probe against the installed packed backend as above. Link the diagnostic binary with `-DMP_DIRECT_MATH` and `-lggml-metal` using `lib="$work/share/scalar"` resolved to an absolute path. For each 1,024-token fixture run the ordinary binary with width 1 and the diagnostic binary twice with widths 8 and −8 in separate processes. Set `MP_AUDIT_TOKEN` as above and use `MP_DIRECT_MASK=31` for the diagnostic. The `MP_LOGITS` lines must match in all three logs. Each hashes the raw FP32 vocabulary scores for every retained prediction in order, including the first token and the replacement at a rejection. Require zero first mismatch as well. Rerun the positive width without `MP_AUDIT_TOKEN` for a target-only timing.

The server experiment has no global mask. The graph must expose a b13044 output called `result_output` with two to eight logit vectors. This differentiates a verification block from an ordinary prompt tail with a single output. Graphs without this signal retain the original dispatch. Compare the generated token IDs and text with a matching direct fixture. The checker saves a diagnostic even on changed output and fails if tracing was requested but no verification graph was seen. Traced requests are single-pass checks, not release benchmarks.

To repeat the Q8-only two-column server comparison, repeat both `check_verified_mtp` commands with `"$work/server/q8pair"` and new output filenames. Server logs are written alongside the reports with a `.server.log` suffix. Compare completed request time as well as the two throughput measurements. No experimental build here replaces the installed runner.

### Draft vocabulary and recent prompt history

These b13044 experiments use an isolated server, one greedy, fresh, text-only sequence, a separate single-layer MTP head and the current Q8 two-column verifier. Leave the installed backend intact. The local `orders` and `code` controls must be the 1,024-token fixtures described above.

```sh
python3 -m validation.gguf.build_k_locality --source "$src" --release "$root/stock" --out "$work/locality"
python3 -m validation.gguf.screen_schedules k-locality "$work/locality" "$work/locality.json" --rounds 2
python3 -m validation.gguf.build_draft_rows --source "$src" --release "$root/stock" --out "$work/rows"
lib="$(cd "$work/rows/draft" && pwd)"
clang++ -std=c++17 -O2 -I "$work/rows/source/ggml/include" validation/gguf/draft_rows_probe.cpp \
  -L "$lib" -lggml-base -lggml-metal -Xlinker -rpath -Xlinker "$lib" -o "$work/row-check"
"$work/row-check"
python3 -m validation.gguf.build_draft_history --source "$src" --server "$lib" --out "$work/window"
```

The last command rebuilds only the draft driver's library for use in the copied server. Its build directory also contains local compilation dependencies. Use the same copied server for the control and candidate.

```sh
(
  unset MP_DRAFT_START MP_DRAFT_ROWS
  export MP_TRACE_VERIFY=1
  for name in orders code; do
    lib="$work/window/history"
    python3 -m validation.gguf.check_verified_mtp "$lib" "$model" "$work/$name" "$work/$name-direct.json" --depth 0
    python3 -m validation.gguf.check_verified_mtp "$lib" "$model" "$work/$name" "$work/$name-full.json" --depth 3
    MP_DRAFT_ROWS=65536 python3 -m validation.gguf.check_verified_mtp "$lib" "$model" "$work/$name" "$work/$name-64k.json" --depth 3
    read -r length rest < "$work/$name/ids.txt"
    MP_DRAFT_ROWS=65536 MP_DRAFT_START=$((length-256)) python3 -m validation.gguf.check_verified_mtp \
      "$lib" "$model" "$work/$name" "$work/$name-256.json" --depth 3
  done
)
```

`MP_DRAFT_ROWS` keeps the first 16,384, 32,768, 65,536 or 131,072 rows of a recognized Q6_K draft output. Other proposal logits become negative infinity. This relies on vocabulary order, so test each tokenizer and language. The separate target graph scores its full vocabulary. `MP_DRAFT_START` gives the first absolute token position the draft head should consume. Only initial text tokens without requested output can be skipped. The target still reads the entire prompt. Supply the start for a single known-length prompt, never a persistent server. Do not combine this test with prefix reuse, simultaneous requests, multimodal inputs or probabilistic sampling.

The checker requires an exact trace of the skipped prefix and compares every generated token and the text digest with direct generation. A timing from a mismatching run cannot support a speed claim. `draft_ms` is b13044's reported time for proposal generation. It excludes verification and catch-up. Exclude model loading and weight checks from request timings.

To test other proposal widths, change `--depth` to 1, 2 or 5 with a fresh output filename. For a width-three head try `MP_DRAFT_ROWS=16384` and `32768` separately. For the 2,048-token draft history use `MP_DRAFT_START=$((length-2048))`. Pass the successful JSON files from one experiment, in acquisition order, to the report tool.

```sh
python3 -m validation.gguf.draft_report "$work/results.json" "$work/orders-direct.json" "$work/orders-full.json" "$work/orders-64k.json" "$work/orders-256.json"
```

For a repeat test, warm both modes first, then run five fresh pairs per fixture, swapping order after each pair. Use `--pairs` with the ten timed files in acquisition order. The report checks the build, input and answer hashes and rejects comparisons across different settings for the same candidate. Each paired saving is relative to that pair's direct wall time. The macOS CLI records the child process peak resident set across its lifetime, including model load. Use one invocation per trial. This is a process measurement and includes mapped pages.

For the separate multilingual test, use the same model and the following fresh fixture. It combines fictional Thai, Japanese and Chinese support tickets. The output counter counts all generated IDs greater than or equal to 65,536, including the first token. A high count can make the prefix ineffective as a source of guesses.

```sh
python3 -m validation.gguf.verification_fixture "$root" "$model" "$work/tickets" --length 4096 --count 192 --tickets
(
  unset MP_DRAFT_START MP_DRAFT_ROWS
  export MP_TRACE_VERIFY=1
  lib="$work/window/history"
  python3 -m validation.gguf.check_verified_mtp "$lib" "$model" "$work/tickets" "$work/tickets-direct.json" --depth 0
  MP_DRAFT_ROWS=65536 python3 -m validation.gguf.check_verified_mtp "$lib" "$model" "$work/tickets" "$work/tickets-64k.json" --depth 3
  python3 -m validation.gguf.check_verified_mtp "$lib" "$model" "$work/tickets" "$work/tickets-full.json" --depth 3
  MP_DRAFT_ROWS=131072 python3 -m validation.gguf.check_verified_mtp "$lib" "$model" "$work/tickets" "$work/tickets-128k.json" --depth 3
)
```

### Profiling the verifier and testing tiled copies

Start with the previous section's isolated server and reference fixtures. The following commands also work with a fresh copy of the stock release as the library source if the draft driver is left unmodified. Keep that choice fixed between variants.

```sh
runtime="$work/window/history"
python3 -m validation.gguf.build_verify_trace --source "$src" --release "$runtime" --out "$work/phase"
MP_TRACE_VERIFY=1 MP_DRAFT_ROWS=65536 python3 -m validation.gguf.check_verified_mtp \
  "$work/phase/sample" "$model" "$work/orders" "$work/trace.json" --depth 3
python3 -m validation.gguf.verify_phase_report "$work/trace.json" "$work/phases.json"
python3 -m validation.gguf.build_tiled_copy --source "$src" --release "$runtime" --out "$work/tile"
python3 -m validation.gguf.screen_schedules tile-copy "$work/tile" "$work/tile-check.json" --rounds 4
python3 -m validation.gguf.build_verify_columns --source "$src" --release "$runtime" --out "$work/columns"
python3 -m validation.gguf.screen_schedules verify-columns "$work/columns" "$work/column-check.json" --rounds 2
```

The profiler splits sampled command buffers at fusion boundaries. It assigns each duration to the first operation in that interval and checks that the ranges cover each sampled graph exactly once. Interpret the query length from attention, since the draft projection can have several streams per token. The diagnostic changes command scheduling. Use the uninstrumented build to measure request latency. Inspect the `failures` object of each kernel screen and exclude any variant with changed FP32 scores.

```sh
(
  unset MP_DRAFT_START MP_DRAFT_ROWS
  export MP_TRACE_VERIFY=1 MP_TRACE_COPY=1
  for variant in tile16 baseline; do
    MP_DRAFT_ROWS=65536 python3 -m validation.gguf.check_verified_mtp \
      "$work/tile/$variant" "$model" "$work/orders" "$work/mtp-$variant.json" --depth 3
  done
  python3 -m validation.gguf.tiled_report "$work/mtp-copy.json" --trace \
    --pair "$work/mtp-baseline.json" "$work/mtp-tile16.json"
)
```

For a direct control, repeat both trials with `--depth 0`, no `MP_DRAFT_ROWS` and new output files. For 32K code use the code fixture. Each pair requires identical inference settings, target ID and text digests, draft counts, verifier widths and runtime libraries except for the Metal library under test. The trace flag checks actual copy dispatches in the isolated experimental builds. Omit `--trace` for direct comparisons of the packaged packed and tiled libraries.

### Check the selected Q6 output projection

The isolated `verified` build uses the 16 × 16 tiled copy and only the four-column Q6_K vocabulary projection from the vector experiment. Keep the Q5_K implementation unchanged. The two recorded fixtures must match [the packed direct score reference](../../evidence/qwen4/verification-logits.json). The negative width forces one rejection at each position from one through seven. The audit hashes the full vocabulary at every retained position. It rejects missing or masked Q6 target dispatches.

```sh
python3 -m validation.gguf.build_verify_selected --source "$src" --release "$runtime" --out "$work/selected"
lib="$(cd "$work/selected/verified" && pwd)"
clang++ -std=c++17 -O3 -I "$work/selected/source/ggml/include" -I "$work/selected/source/include" \
  validation/gguf/verify_blocks.cpp -L "$lib" -lllama -lggml -lggml-base -lggml-cpu \
  -Xlinker -rpath -Xlinker "$lib" -o "$work/selected/probe"
(
  unset MP_DRAFT_START MP_DRAFT_ROWS
  export MP_TRACE_VERIFY=1 MP_TRACE_COPY=1
  for name in orders code; do
    watch=674
    if [ "$name" = code ]; then watch=382; fi
    MP_AUDIT_TOKEN=$watch "$work/selected/probe" "$model" "$work/$name/ids.txt" -8 \
      > "$work/$name-scores.json" 2> "$work/$name-scores.log"
  done
)
python3 -m validation.gguf.verify_selected_report evidence/qwen4/verification-logits.json "$lib" "$work/checked.json" \
  --case "$work/orders" "$work/orders-scores.json" "$work/orders-scores.log" \
  --case "$work/code" "$work/code-scores.json" "$work/code-scores.log"
```

Use `check_verified_mtp` at depth three with the same 65,536-row draft on both `$work/tile/tile16` and `$lib` to measure generation. The draft projection is separate from the full vocabulary evaluated by the target. Use fresh filenames and compare successful runs with `tiled_report --q6`. The comparison checks that the tiled copies are identical, that only the candidate uses the Q6 vector projection, and that its dispatch count matches the actual graph widths. To repeat the full-score audit at the live block size, substitute `-4` for `-8` and use new output files.

### Check short expert dispatches and the replay convolution

These builds use the isolated runtime above. The trace splits Metal commands and copies route IDs to the CPU. Keep its logs private and use it only for counts. Run one request per server. The report requires 40 layer records on every fifth four-token graph starting at graph one, eight distinct selections per token, and an exact direct answer.

```sh
python3 -m validation.gguf.build_route_trace --source "$src" --release "$runtime" --out "$work/trace"
python3 -m validation.gguf.build_verify_routes --source "$src" --release "$runtime" --out "$work/expert"
python3 -m validation.gguf.build_replay_conv --source "$src" --release "$runtime" --out "$work/replay"
python3 -m validation.gguf.screen_schedules routes "$work/expert" "$work/expert.json" --rounds 2
python3 -m validation.gguf.screen_schedules replay-conv "$work/replay" "$work/conv.json" --rounds 4
```

Inspect `failures` before testing any candidate on a model. The fixed-depth Q5 unroll failed on M5. The `lanes` variant leaves Q5 untouched. The `fused` build adds the prompt operation to `lanes`. Link the full-score probe separately against `$work/expert/lanes` and `$work/replay/fused` as above, using each build's own headers and fresh paths. Use width `-4` for both.

```sh
(
  unset MP_DRAFT_START
  export MP_TRACE_COPY=1 MP_TRACE_VERIFY=1 MP_DRAFT_ROWS=65536
  for name in orders code; do
    for backend in trace/routes expert/verified replay/fused; do
      python3 -m validation.gguf.check_verified_mtp "$work/$backend" "$model" "$work/$name" \
        "$work/$name-${backend##*/}.json" --depth 3
    done
  done
)
python3 -m validation.gguf.route_report "$work/overlap.json" "$work/orders-routes.json" "$work/code-routes.json"
python3 -m validation.gguf.tiled_report "$work/combined.json" --replay \
  --pair "$work/orders-verified.json" "$work/orders-fused.json" \
  --pair "$work/code-verified.json" "$work/code-fused.json"
```

The replay comparison checks that each missing tiled copy is accounted for by a convolution of the corresponding shape, including the three history positions. Both sides must also have complete Q6 coverage, equal proposal and acceptance counts, matching direct tokens and text, and no prompt-cache hits. Alternate run order for repetitions and use fresh file names.

### Measure IQ4 expert weight reuse

Use the same source, isolated runtime, model and fresh server fixtures as the Q6 check. Build in new directories. The prompt experiment uses the long projection harness. The other two builds exercise four-token dispatches with eight selected experts per token.

```sh
python3 -m validation.gguf.build_expert_banks --source "$src" --release "$runtime" --out "$work/banks"
python3 -m validation.gguf.build_expert_widths --source "$src" --release "$runtime" --out "$work/widths"
python3 -m validation.gguf.build_prompt_reuse --source "$src" --release "$runtime" --out "$work/prompt"
python3 -m validation.gguf.screen_schedules expert-reuse "$work/banks" "$work/banks.json" --rounds 2
python3 -m validation.gguf.screen_schedules expert-widths "$work/widths" "$work/widths.json" --rounds 2
python3 -m validation.gguf.screen_schedules prompt-reuse "$work/prompt" "$work/prompt.json" --rounds 2
```

Check `failures` in each output before comparing timings. The selected `eight` variant places two tokens that chose the same expert on adjacent SIMD groups, with eight independent output rows per group. The `plain8` variant uses the same row count with the original token placement. The `fused` control uses the existing two-row gate and up projections and the replay convolution. All three keep the same complete target vocabulary. The prompt tile experiment stays separate.

Compile the audit against the selected library. Use the direct token fixtures that produced the recorded reference. The old verifier's serialized state hashes are an additional check on these exact fixtures and runtime version.

```sh
lib="$(cd "$work/widths/eight" && pwd)"
clang++ -std=c++17 -O3 -I "$work/widths/source/ggml/include" -I "$work/widths/source/include" \
  validation/gguf/verify_blocks.cpp -L "$lib" -lllama -lggml -lggml-base -lggml-cpu \
  -Xlinker -rpath -Xlinker "$lib" -o "$work/widths/probe"
(
  unset MP_DRAFT_START MP_DRAFT_ROWS
  export MP_TRACE_VERIFY=1
  for name in orders code; do
    watch=674
    if [ "$name" = code ]; then watch=382; fi
    MP_AUDIT_TOKEN=$watch "$work/widths/probe" "$model" "$work/$name/ids.txt" -4 \
      > "$work/$name-eight-scores.json" 2> "$work/$name-eight-scores.log"
  done
  export MP_TRACE_COPY=1 MP_DRAFT_ROWS=65536
  for name in orders code; do
    set -- fused eight
    if [ "$name" = code ]; then set -- eight fused; fi
    for variant in "$@"; do
      python3 -m validation.gguf.check_verified_mtp "$work/widths/$variant" "$model" "$work/$name" \
        "$work/$name-width-$variant.json" --depth 3
    done
  done
)
python3 -m validation.gguf.expert_report evidence/qwen4/verification-logits.json "$work/widths.json" \
  "$lib" "$work/expert-report.json" --states evidence/qwen4/verification-replay-scores.json \
  --case "$work/orders" "$work/orders-eight-scores.json" "$work/orders-eight-scores.log" \
  --case "$work/code" "$work/code-eight-scores.json" "$work/code-eight-scores.log" \
  --pair "$work/orders-width-fused.json" "$work/orders-width-eight.json" \
  --pair "$work/code-width-fused.json" "$work/code-width-eight.json"
```

For the multilingual check, repeat the server pair with the 4K tickets fixture and append its two paths using another `--pair`. The report identifies which prompts have full-score checks. The remaining prompts must still match all direct IDs and text. Keep the logs alongside the JSON files until reporting finishes.

### Measure fused SwiGLU and prompt attention

Use the [expert reuse setup](#measure-iq4-expert-weight-reuse) and a fresh work directory with the orders and code fixtures. Each build starts from the pinned upstream source and the same isolated runtime. These are experimental libraries. No installed backend changes.

```sh
for spec in short_swiglu:short-swiglu gate_rows:gate-rows prompt_heads:prompt-heads attention_index:attention-index; do
  build=${spec%:*}
  suite=${spec#*:}
  python3 -m "validation.gguf.build_$build" --source "$src" --release "$runtime" --out "$work/$build"
  python3 -m validation.gguf.screen_schedules "$suite" "$work/$build" "$work/$suite.json" --rounds 2
done
python3 -m validation.gguf.screen_schedules attention-sustained "$work/attention_index" "$work/sustained.json" --rounds 4
python3 -m validation.gguf.build_glu_attention --source "$src" --release "$runtime" --out "$work/joint"
for suite in joint-glu joint-attention; do
  python3 -m validation.gguf.screen_schedules "$suite" "$work/joint" "$work/$suite.json" --rounds 2
done
python3 -m validation.gguf.screen_schedules joint-causal "$work/joint" "$work/joint-causal.json" --rounds 4
```

Inspect each file for failures. The joint screens use the same two library hashes as the server comparison. The control is the paired eight-row implementation. The candidate uses interleaved two-row gate and up projections for eligible four-token graphs and a 32-query grid for grouped sparse attention.

```sh
lib="$(cd "$work/joint/selected" && pwd)"
clang++ -std=c++17 -O3 -I "$work/joint/source/ggml/include" -I "$work/joint/source/include" \
  validation/gguf/verify_blocks.cpp -L "$lib" -lllama -lggml -lggml-base -lggml-cpu \
  -Xlinker -rpath -Xlinker "$lib" -o "$work/joint/probe"
(
  unset MP_DRAFT_START MP_DRAFT_ROWS
  export MP_TRACE_VERIFY=1
  for name in orders code; do
    watch=674
    if [ "$name" = code ]; then watch=382; fi
    MP_AUDIT_TOKEN=$watch "$work/joint/probe" "$model" "$work/$name/ids.txt" -4 \
      > "$work/$name-joint.json" 2> "$work/$name-joint.log"
  done
  export MP_TRACE_COPY=1 MP_DRAFT_ROWS=65536
  for name in orders code; do
    set -- eight selected
    if [ "$name" = code ]; then set -- selected eight; fi
    for variant in "$@"; do
      python3 -m validation.gguf.check_verified_mtp "$work/joint/$variant" "$model" "$work/$name" \
        "$work/$name-joint-$variant.json" --depth 3
    done
  done
)
python3 -m validation.gguf.glu_report evidence/qwen4/verification-logits.json \
  evidence/qwen4/verification-replay-scores.json "$work/joint" "$work/joint-report.json" \
  --screens "$work/joint-glu.json" "$work/joint-attention.json" \
  --case "$work/orders" "$work/orders-joint.json" "$work/orders-joint.log" \
  --case "$work/code" "$work/code-joint.json" "$work/code-joint.log" \
  --pair "$work/orders-joint-eight.json" "$work/orders-joint-selected.json" \
  --pair "$work/code-joint-eight.json" "$work/code-joint-selected.json"
```

For the third workload include the 4K tickets fixture in the server loop only and append its pair to the report command. Preserve the server logs. The report checks the recorded Qwen4 prompt sizes, target and draft work, active kernel counts, scores, rollback states, token IDs and text. These dispatch counts are specific to the measured fixtures and batching settings.

### Measure the expert block and dense prompt projections

Start with the pinned runtime and direct fixtures from the [IQ4 setup](#measure-iq4-expert-weight-reuse). Use fresh build and result paths. The first expert probe constructs the weighted sum incrementally. The ordered probe expands the views before the additions as in the model and requires the eight-expert reduction pipeline. Both include a separate down-only graph. The route IDs and weights are synthetic. Each probe hashes complete outputs.

```sh
python3 -m validation.gguf.build_down_rows --source "$src" --release "$runtime" --out "$work/down"
python3 -m validation.gguf.screen_schedules expert-block "$work/down" "$work/block.json" --rounds 2
python3 -m validation.gguf.screen_schedules ordered-block "$work/down" "$work/ordered.json" --rounds 4
for name in reuse pitch; do
  python3 -m "validation.gguf.build_dense_$name" --source "$src" --release "$runtime" --out "$work/dense-$name"
  python3 -m validation.gguf.screen_schedules "dense-$name" "$work/dense-$name" "$work/dense-$name.json" --rounds 2
done
python3 -m validation.gguf.build_block_selected --source "$src" --release "$runtime" --out "$work/block-pair"
for suite in selected-block selected-dense; do
  python3 -m validation.gguf.screen_schedules "$suite" "$work/block-pair" "$work/$suite.json" --rounds 2
done
python3 -m validation.gguf.screen_schedules q5-prompt "$work/block-pair" "$work/q5-prompt.json" --rounds 4
```

Inspect each file for failures. The Q5 prompt probe uses full and partial batches of 2,048 and 2,044 columns, plus a smaller projection. Use 16 warmups and 65 timed samples per shape. Both libraries use the previous eight-query attention schedule. Only the candidate changes the routed expert block and the shared-memory stride for Q5 weights.

```sh
lib="$(cd "$work/block-pair/selected" && pwd)"
clang++ -std=c++17 -O3 -I "$work/block-pair/source/ggml/include" -I "$work/block-pair/source/include" \
  validation/gguf/verify_blocks.cpp -L "$lib" -lllama -lggml -lggml-base -lggml-cpu \
  -Xlinker -rpath -Xlinker "$lib" -o "$work/block-pair/probe"
(
  unset MP_DRAFT_START MP_DRAFT_ROWS MP_TRACE_COPY
  export MP_TRACE_VERIFY=1
  for name in orders code; do
    watch=674
    if [ "$name" = code ]; then watch=382; fi
    MP_AUDIT_TOKEN=$watch "$work/block-pair/probe" "$model" "$work/$name/ids.txt" -4 \
      > "$work/$name-block.json" 2> "$work/$name-block.log"
  done
  export MP_TRACE_COPY=1 MP_DRAFT_ROWS=65536
  for name in orders code; do
    set -- eight selected
    if [ "$name" = code ]; then set -- selected eight; fi
    for variant in "$@"; do
      python3 -m validation.gguf.check_verified_mtp "$work/block-pair/$variant" "$model" "$work/$name" \
        "$work/$name-block-$variant.json" --depth 3
    done
  done
)
python3 -m validation.gguf.glu_report --block evidence/qwen4/verification-logits.json \
  evidence/qwen4/verification-replay-scores.json "$work/block-pair" "$work/block-report.json" \
  --screens "$work/selected-block.json" "$work/selected-dense.json" \
  --case "$work/orders" "$work/orders-block.json" "$work/orders-block.log" \
  --case "$work/code" "$work/code-block.json" "$work/code-block.log" \
  --pair "$work/orders-block-eight.json" "$work/orders-block-selected.json" \
  --pair "$work/code-block-eight.json" "$work/code-block-selected.json"
```

To include multilingual results add the tickets fixture to the server loop and append its pair. Leave `MP_TRACE_COPY` unset for the score audit so each fusion is logged. Enable it on both server builds for symmetric logging. One line per down projection records its row count and whether that encoder has seen a fusion since the previous down projection. A boundary between command encoders can clear this flag. Use only the separate diagnostic for exact gate counts.

Check other model families using the same stock b13044 runtime. Run the following once per GGUF with a unique output path. The test covers direct generation with speculation disabled. It does not establish support for draft verification on the other models.

```sh
MP_TRACE_VERIFY=1 MP_DRAFT_ROWS=65536 MP_DRAFT_START=256 \
  python3 -m validation.gguf.transfer_dense "$other_model" "$stock" "$work/block-pair" "$output" selected
```

### Separate the expert block, dense layout and draft replay

This experiment needs the clean b13044 source tree, CMake, Ninja, and the [draft runtime](#draft-vocabulary-and-recent-prompt-history). Use the same direct fixtures as above, with 1,024 outputs for orders and code and 192 for the 4K multilingual tickets fixture. Use fresh output paths on a Mac with enough memory. The builders copy the source into separate directories. They leave the installed backend alone.

```sh
runtime="$work/window/history"
python3 -m validation.gguf.build_split_paths --source "$src" --release "$runtime" --out "$work/split"
python3 -m validation.gguf.build_replay_prune --source "$src" --base "$work/split/expert" --out "$work/replay"
python3 -m validation.gguf.build_verify_teams --source "$src" --release "$runtime" --out "$work/teams"
python3 -m validation.gguf.screen_schedules verify-teams "$work/teams" "$work/teams.json" --rounds 4
```

Inspect the screen for failures. It checks all output bytes on eight shapes, the selected Metal pipelines, and unmasked Q6 dispatches. The large vocabulary probe cycles 32 deterministic weight rows to limit setup time. The smaller head uses distinct rows. All schedules use the same expert path and the original Q5 prompt stride.

```sh
lib="$(cd "$work/replay/runtime" && pwd)"
(
  set -e
  unset MP_DRAFT_START MP_DRAFT_REPLAY
  export MP_TRACE_VERIFY=1 MP_TRACE_COPY=1 MP_DRAFT_ROWS=65536
  for variant in eight expert dense selected; do
    python3 -m validation.gguf.check_verified_mtp "$work/split/$variant" "$model" \
      "$work/orders" "$work/split-$variant.json" --depth 3
  done
  for variant in selected dense expert eight; do
    python3 -m validation.gguf.check_verified_mtp "$work/split/$variant" "$model" \
      "$work/orders" "$work/reverse-$variant.json" --depth 3
  done
  for name in orders code tickets; do
    case "$name" in
      orders) set -- all off ;;
      code) set -- off all ;;
      tickets) set -- off ffn attention cache all ;;
    esac
    for mode in "$@"; do
      unset MP_DRAFT_REPLAY
      if [ "$mode" != off ]; then export MP_DRAFT_REPLAY="$mode"; fi
      python3 -m validation.gguf.check_verified_mtp "$lib" "$model" "$work/$name" \
        "$work/$name-replay-$mode.json" --depth 3
    done
  done
)
```

Each mode applies to a fresh process. The first three modes require at least 256 draft tokens and zero requested outputs. The `ffn` mode stops after attention, `attention` keeps the query projection and persistent writes, and `cache` keeps only work needed for those writes. The `all` mode extends cache-only execution to short catch-up batches. Target verification and proposal steps that need outputs retain their normal graph. Leave `MP_DRAFT_REPLAY` unset for the control.

For the separate target check, force three rejections and compare retained scores and serialized states with the recorded direct fixtures. This probe never exercises the draft head. Keep the server logs next to their JSON files for the replay check.

```sh
clang++ -std=c++17 -O3 -I "$work/replay/source/ggml/include" -I "$work/replay/source/include" \
  validation/gguf/verify_blocks.cpp -L "$lib" -lllama -lggml -lggml-base -lggml-cpu \
  -Xlinker -rpath -Xlinker "$lib" -o "$work/replay/probe"
(
  unset MP_TRACE_COPY MP_DRAFT_REPLAY MP_DRAFT_ROWS MP_DRAFT_START
  for name in orders code; do
    watch=674
    if [ "$name" = code ]; then watch=382; fi
    MP_TRACE_VERIFY=1 MP_AUDIT_TOKEN=$watch "$work/replay/probe" "$model" "$work/$name/ids.txt" -4 \
      > "$work/$name-target.json" 2> "$work/$name-target.log"
  done
)
python3 -m validation.gguf.replay_prune_report "$work/split" "$lib" "$work/replay.json" \
  --split "$work/split-eight.json" "$work/split-expert.json" "$work/split-dense.json" "$work/split-selected.json" \
  --reverse "$work/reverse-selected.json" "$work/reverse-dense.json" "$work/reverse-expert.json" "$work/reverse-eight.json" \
  --short "$work/tickets-replay-off.json" "$work/tickets-replay-ffn.json" "$work/tickets-replay-attention.json" \
    "$work/tickets-replay-cache.json" "$work/tickets-replay-all.json" \
  --long "$work/orders-replay-off.json" "$work/orders-replay-all.json" \
  --long "$work/code-replay-off.json" "$work/code-replay-all.json" \
  --audit "$work/orders" "$work/orders-target.json" "$work/orders-target.log" \
  --audit "$work/code" "$work/code-target.json" "$work/code-target.log"
```

To exercise direct fallback with the replay switch enabled, use a new output filename for each additional model. This only tests the non-speculative path.

```sh
MP_DRAFT_REPLAY=all MP_TRACE_VERIFY=1 MP_DRAFT_ROWS=65536 MP_DRAFT_START=256 \
  python3 -m validation.gguf.transfer_dense "$other_model" "$stock" "$work/replay" "$output" runtime
```

To test the four-row Q5 kernel on the same replay build, combine the selected Metal library with the existing llama build. Use the previous cache-only server results as controls. The microbenchmark control was independently compiled from the same expert-only sources. The report checks the candidate binary against the screen, requires its pipeline in the target audit and verifies a matching live workload.

```sh
python3 - "$work" <<'PY'
from pathlib import Path
import sys
from validation.gguf.build_replay_prune import install
root = Path(sys.argv[1])
install(root / "teams/q5four", root / "replay/build", root / "four-row")
PY
lib="$(cd "$work/four-row" && pwd)"
clang++ -std=c++17 -O3 -I "$work/replay/source/ggml/include" -I "$work/replay/source/include" \
  validation/gguf/verify_blocks.cpp -L "$lib" -lllama -lggml -lggml-base -lggml-cpu \
  -Xlinker -rpath -Xlinker "$lib" -o "$work/four-row-probe"
(
  set -e
  unset MP_TRACE_COPY MP_DRAFT_START MP_DRAFT_ROWS MP_DRAFT_REPLAY
  export MP_TRACE_VERIFY=1
  for name in orders code; do
    watch=674
    if [ "$name" = code ]; then watch=382; fi
    MP_AUDIT_TOKEN=$watch "$work/four-row-probe" "$model" "$work/$name/ids.txt" -4 \
      > "$work/$name-four-target.json" 2> "$work/$name-four-target.log"
  done
  for name in orders code; do
    MP_TRACE_COPY=1 MP_DRAFT_ROWS=65536 MP_DRAFT_REPLAY=all \
      python3 -m validation.gguf.check_verified_mtp "$lib" "$model" "$work/$name" "$work/$name-four.json" --depth 3
  done
)
python3 -m validation.gguf.verify_teams_report "$work/teams.json" "$work/replay/runtime" "$lib" "$work/four.json" \
  --case "$work/orders" "$work/orders-replay-all.json" "$work/orders-four.json" "$work/orders-four-target.json" "$work/orders-four-target.log" \
  --case "$work/code" "$work/code-replay-all.json" "$work/code-four.json" "$work/code-four-target.json" "$work/code-four-target.log"
```
