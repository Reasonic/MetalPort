# Faster first tokens for long Qwen4 prompts on M5

See the [second optimization pass](QWEN4_PREFILL_V2.md) for the latest 16K and 32K results and a direct comparison with this build.

**On a 10-core M5 with 32 GB of unified memory, the first token of a 16,384-token request arrived 8.53 seconds sooner.** Reading the prompt ran at 605 tokens/s, up from 460 on the official release. Generating the answer stayed near 33 tokens/s.

This is an optional llama.cpp Metal backend built from MetalPort's validation tools. The normal MetalPort runtime and installed llama.cpp binaries are unchanged.

## Fresh prompts

Each row compares the same token IDs on one Mac with a running server. The [orders measurements](../evidence/qwen4/iq4-prefill.json) use the same batch and microbatch settings as the [previous best fresh prompt run](QWEN4_30_ROUNDS.md). All three builds received a full-length warmup followed by three timed requests per length. The median excludes server startup and warmup. Timing begins after tokenization and ends when the client receives the first generated token. There was no cached prefix, context shift, draft model or overlap with other inference runs.

| Orders input | Official release | Unmodified rebuild | Grouped kernel | Time saved vs release | Input tokens/s, release → grouped |
|---|---:|---:|---:|---:|---:|
| 8,192 | 16.32 s | 15.39 s | 13.41 s | 17.8% | 502 → 611 |
| 16,384 | 35.60 s | 34.05 s | 27.06 s | 24.0% | 460 → 605 |

Compared with the faster unmodified rebuild, the first token arrived 12.9% sooner at 8K and 20.5% sooner at 16K. At 16K the full response took 32.86 seconds, down from 41.29 seconds on the official release and 39.42 seconds on the unmodified rebuild. The optimized run decoded at 33.39 tokens/s versus 33.55 on the release and 35.63 on the rebuild. The kernel only targets prefill. All comparisons use 192 greedy output tokens. The [validator](../validation/gguf/prefill_trials.py) requires matching output text and token IDs including warmups, zero reuse and identical request settings. The runs used one machine and a fixed build order, so small timing differences could reflect system load or temperature.

## A 32K code prompt

For a [separate 32,768-token test](../evidence/qwen4/iq4-prefill-source.json), the model read an excerpt of b13044's `ggml/src/ggml.c` and was asked to explain control flow and suggest tests. This time the grouped build ran first, followed by the official release. Both used a 34,816-token context and the same batch settings as the orders test. Each received one warmup and three timed requests. All eight responses had identical text and generated token IDs.

| Build | First token across three runs | Median first token | Input tokens/s | Full response |
|---|---|---:|---:|---:|
| Official release | 72.56, 74.59, 74.08 s | 74.08 s | 442 | 80.04 s |
| Grouped kernel | 53.11, 52.84, 52.84 s | 52.84 s | 620 | 58.41 s |

The first token arrived **21.24 seconds sooner** (28.7% less waiting). Input throughput rose 40.2%. The longer test used different content, so the change in speedup between 16K and 32K cannot be attributed solely to context length.

## Where the time went

The diagnostic build measured command-buffer GPU durations in four graphs during a separate 16K prompt. Flash Attention accounted for 20.4%, 41.4%, 44.6% and 45.5% of the summed durations. From the first sample to the last, attention grew from 358 ms to 1,159 ms. Over the same samples, standard and routed matrix multiplication combined went from 847 ms to 820 ms. These timings include the cost of splitting the graph and serve only to identify bottlenecks.

The [isolated attention timings](../evidence/qwen4/iq4-prefill-tensors.json) show a larger gain than the complete application. For 1,024 queries, 16,384 cached positions, 16 query heads and two KV heads, the median of seven calls fell from **125.96 to 45.25 ms** (2.78×). With interleaved heads, 513 queries and 8,192 positions, the median fell from 48.06 to 18.19 ms. Small calls varied by fractions of a millisecond and some were slower. The two libraries produced identical bytes for all 7,742,976 output values across ten cases.

## What changed

When four query heads use one key/value head and the same sparse selection, they can read the keys and values together. The [Metal kernel](../validation/gguf/sparse_heads.metal) keeps each query and its running result in registers. Each head still computes its own scores, softmax and weighted sum. The indexer, selected tokens, KV cache format and model weights are unchanged.

The [opt-in build](../validation/gguf/build_prefill.py) targets the Metal backend of llama.cpp b13044. It uses tensor shapes and attention settings to select the kernel. There is no model-name check. It requires a sparse prefill batch over 32 queries, FP16 keys and values, head dimension 256, a shared mask and a multiple of four query heads per KV head. The original backend handles dense attention, generation, incompatible group sizes, attention sinks, bias, logit soft caps and insufficient shared memory. Only Qwen4-35B-A3B UD-IQ4_XS has been tested end to end here.

An early implementation changed some low bits when the compiler combined rescaling and accumulation. An explicit rounding step kept the two operations separate. The [standalone tensor check](../validation/gguf/sparse_probe.cpp) covers different head ratios, strided views, multiple sequences, padding, soft caps, dense attention and short decode. It compares every FP32 output byte and rejects non-finite values. This is a regression check against the unmodified backend. Matching a sample of greedy outputs cannot establish identical behavior for every input or compiler.

## Try it on a Mac

Use a clean [llama.cpp b13044 source tree](https://github.com/ggml-org/llama.cpp/tree/b13044), the [official ARM64 binaries and two verified weights](QWEN4_BENCHMARK.md#running-the-4k-and-16k-test), macOS command line tools, CMake and Ninja. From the MetalPort root, set `source_dir` to the source tree, `release` to the directory containing `llama-server` and `model` to the first GGUF shard. Use a fresh output directory. The builder verifies the files it patches and leaves the original release untouched.

```sh
dir=.cache/qwen4-prefill
python3 -B -m validation.gguf.build_prefill --source "$source_dir" --release "$release" --out "$dir"
python3 -B -m validation.gguf.check_sparse "$dir" "$dir/tensors.json"
```

After the tensor check passes, use `"$dir/grouped/llama-server"` in place of the release server. The measured configuration for this 32 GB Mac was

```sh
"$dir/grouped/llama-server" -m "$model" --host 127.0.0.1 --offline \
  -np 1 -c 18432 -fa on -ngl 99 -fit off -lm mmap -t 4 \
  -ot per_layer_token_embd=CPU -lzm on -b 3072 -ub 1024 \
  --no-cache-prompt --no-context-shift
```

Stop the server before running the comparison. The benchmark starts its own servers serially. The release is the official binary. Stock is a local build without kernel changes. Grouped is the optimized local build.

```sh
for mode in release grouped stock; do
  server="$dir/$mode/llama-server"
  if [ "$mode" = release ]; then server="$release/llama-server"; fi
  python3 -B -m validation.gguf.orders --server "$server" --model "$model" \
    --cpu-ple --profile b3072+ub1024 --lengths 8192 16384 \
    --tokens 192 --repeats 3 --out "$dir/$mode.json" || break
done
python3 -B -m validation.gguf.prefill_trials --release "$dir/release.json" \
  --stock "$dir/stock.json" --grouped "$dir/grouped.json" --output "$dir/report.json"
```

To collect diagnostic timings separately, run `validation.gguf.orders` with the `profile/llama-server` executable, `--lengths 16384 --repeats 1` and a new output filename. Pass its log to the comparison with `--profile-log`. The profiler splits selected graphs into smaller command buffers. Its GPU times help locate expensive operations and are excluded from latency comparisons.

## Test on source code

The runner takes a UTF-8 source file and uses as many tokens from the start as fit alongside the chat template and question. It reports the file and input digests. A short file fails the length check. Use a larger context than the prompt plus the requested output. This example uses the same source tree as the build and reverses the order of the tested servers.

```sh
for mode in grouped release; do
  server="$dir/$mode/llama-server"
  if [ "$mode" = release ]; then server="$release/llama-server"; fi
  python3 -B -m validation.gguf.orders --server "$server" --model "$model" \
    --cpu-ple --profile b3072+ub1024 --context 34816 --lengths 32768 \
    --source-file "$source_dir/ggml/src/ggml.c" --tokens 192 --repeats 3 \
    --out "$dir/code-$mode.json" || break
done
python3 -B -m validation.gguf.prefill_trials --release "$dir/code-release.json" \
  --grouped "$dir/code-grouped.json" --output "$dir/code-report.json"
```
