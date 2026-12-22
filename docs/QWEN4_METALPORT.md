# Qwen4 on the MetalPort GGUF backend

MetalPort can now build and launch an isolated llama.cpp Metal backend for Qwen4-35B-A3B. It runs locally with existing GGUF weights. The build leaves the original llama.cpp installation and the PyTorch runtime untouched. This is an opt-in path tested on a 10-core M5 MacBook Pro with 32 GB of unified memory.

## Build once

Use the MetalPort checkout that contains this command, Python 3.11+, CMake, Ninja and the Apple command line tools. The build requires an Apple silicon Mac and an SDK that supports the Metal tensor operations used by the kernels. We tested the M5 only. Use trusted sources and binaries. Building runs CMake from the supplied source tree.

1. Download and extract the [b13044 source](https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13044.tar.gz) and the [official macOS ARM64 release](https://github.com/ggml-org/llama.cpp/releases/download/b13044/llama-b13044-bin-macos-arm64.tar.gz). Use the release directory containing `llama-server` and its libraries. The builder checks the server, stock Metal library and the source files it patches.
2. Put both [UD-IQ4_XS shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-IQ4_XS) together. Allow about 32 GB of disk space for these weights. See the [checksums](QWEN4_BENCHMARK.md#running-the-4k-and-16k-test).
3. Adjust these paths and run the following from the repository root in a virtual environment.

```sh
python -m pip install .
src="$HOME/Downloads/llama.cpp-b13044"
release="$HOME/Downloads/llama-b13044"
model="$HOME/Models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
backend="$HOME/Library/Caches/MetalPort/qwen4-b13044"
metalport gguf build --source "$src" --release "$release" --out "$backend"
```

Choose a new output directory outside both input directories. The build creates a stock copy, the [packed sparse attention backend](QWEN4_SPARSE.md) and three experimental variants. Use `--variant staged` for [staged expert inputs](QWEN4_STAGING.md) or `--variant vector` for staging plus vectorized recurrent updates. The new `--variant tiled` uses a [tiled transpose](QWEN4_VERIFIER.md#tiled-transpose-for-prompt-processing) on eligible strided FP32 copies. Build a fresh backend directory to try it. The [packaged 16K check](../evidence/qwen4/verification-copy-cli.json) found little difference in direct generation. The larger benefit occurred during speculative prompt processing in a separate experimental server. The CLI keeps direct generation and the packed backend as defaults. Ordinary `metalport run` scripts are unaffected.

## Ask a question

```sh
metalport gguf run --backend "$backend" --model "$model" \
  --prompt "Explain how a compiler works in two paragraphs." --verify
```

Use `--file notes.txt` for a long UTF-8 prompt, and raise `--context` to fit both the prompt and the output budget. The default is 18,432 context tokens and up to 512 output tokens. The command starts an offline server on loopback, uses the model's chat template and returns the raw completion. The server exits after the request. Model loading can take several seconds.

With `--verify`, MetalPort first runs the original build, then the selected backend. It returns an answer only when input IDs, generated IDs and text match exactly. This costs two model loads. Without verification, only the selected backend runs. For Python, use the same model and backend paths.

```python
from metalport.gguf import generate

answer = generate(
    "/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    "Explain how a compiler works in two paragraphs.",
    backend="/path/to/qwen4-b13044",
    verify=True,
)
print(answer)
```

## Run the paired benchmark

```sh
metalport gguf benchmark --backend "$backend" --model "$model" \
  --length 16384 --output results-16k.json

metalport gguf benchmark --backend "$backend" --model "$model" \
  --length 32768 --source-file "$src/ggml/src/ggml.c" \
  --optimized-first --output results-32k.json
```

The first test asks for an analysis of synthetic orders. The second asks about a source file. Use fresh output paths. Each command hashes the weights once, runs both builds and records only timings, settings, counts and hashes. The reports omit prompt and response text. The server processes one full warmup and three timed requests per build. Use `--repeats` to increase the sample count.

Both builds use the b13044 server with Flash Attention, CPU-mapped per-layer embeddings, a 4,096-token batch and 2,048-token microbatches. Each fresh prompt generates 192 greedy tokens without speculation. A comparison fails on prompt reuse, truncation, changed settings or any difference in input tokens, generated IDs or output text, including warmups. Each metric is the median of its timed samples. Timing starts after loading the model and preparing the input tokens.

## Results on M5

| Input | Build | Prompt tokens/s | First token | Generated tokens/s | Total for 192 tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| [16K orders](../evidence/qwen4/metalport-16k.json) | Stock | 450.15 | 36.41 s | 35.84 | 41.73 s |
| 16K orders | Packed | **885.73** | **18.50 s** | 35.25 | 23.95 s |
| [32K source code](../evidence/qwen4/metalport-32k.json) | Stock | 431.88 | 75.89 s | 34.12 | 81.53 s |
| 32K source code | Packed | **860.09** | **38.11 s** | 34.60 | 43.62 s |

The packed version read the prompts **1.97×** and **1.99×** as fast. Generation slowed by 1.6% at 16K and improved by 1.4% at 32K. End-to-end response times fell by 42.6% and 46.5% respectively.

The 32 GB M5 read weights from the same external SSD. The two shards matched the pinned SHA-256 checksums. We started with stock at 16K and packed at 32K. Both used the same server executable, offload settings and input IDs. We collected each build's measurements separately with the underlying orders runner, then used the packaged comparison checks to generate the reports. All 16 requests including warmups matched their stock reference for all 192 generated IDs and the text hash. This tests two prompts and one model snapshot on one Mac. It cannot establish identical output on arbitrary prompts or other devices.

The earlier [packed attention results](QWEN4_SPARSE.md) used a different optimized build as their control. The figures above use a fresh stock llama.cpp control. They do not measure a change to PyTorch MPS.

## Optimizing toward 1,200 prompt tokens/s

At the packed medians, 16,384 input tokens take 18.50 seconds to process. The target is 13.65 seconds. For 32,768 tokens the corresponding times are 38.10 and 27.31 seconds. That requires cutting about 26% and 28% of prompt processing time. Faster generation or reusing a prefix cannot close that gap on fresh input.

[Earlier GPU profiling](QWEN4_STAGING.md) attributed about 48% of prompt work to dense projections and attention combined. If those shares still hold, cutting their combined cost in half would save about 24% overall. Getting to 1,200 will likely also require reducing expert projection and intermediate data movement costs. This is an estimate based on a diagnostic trace.

### Kernel checks

Of 24 new kernel schedules, 22 passed their complete tensor checks. Two failed and were excluded from the package. Each candidate ran against the staged library on deterministic inputs. The probe checks complete FP32 output buffers, including side outputs where applicable. It alternates the order of the libraries for four rounds. The numbers below are medians of per-round timings. Isolated kernel timings exclude the rest of the model.

| Experiment | Observation | Decision |
| --- | --- | --- |
| [Recurrent state update](../evidence/qwen4/metalport-recurrent.json) | Four-wide loads and stores cut 2,048-token latency from 5.845 to 5.363 ms. The reduction was 11–12% at 512 and 1,024 tokens. All five schedules matched 19,883,520 FP32 values across 11 outputs. | Offer the vector version as an option. Extra unrolling provided little benefit. Changing row count was slower. |
| [IQ4 expert projections](../evidence/qwen4/metalport-experts.json) | All five schedules matched 16 outputs. Cross-lane shuffles took 28–32% longer. The other variants showed no consistent benefit across balanced and skewed routing. | Keep the existing projection. |
| [Residual and normalization](../evidence/qwen4/metalport-streams.json) | Early stores changed the `streams` and `shared` tensors in both variants. Late stores passed all 35 output checks, but timings varied and the main four-stream case improved by at most 2%. | Reject the two changed results. Keep the other two in validation only. |
| [Dense matrix multiplication](../evidence/qwen4/metalport-dense.json) | All five schedules matched 55,338,572 FP32 values. Grouping two token tiles reduced latency by 0.9% on the large Q5 projection but increased it by 3.9% on the large Q8 case. Double buffering saved 0.3% on large Q5 and cost 0.7% on medium Q5. | Keep the existing tile order and shared memory allocation. |
| [Sparse attention](../evidence/qwen4/metalport-attention.json) | All five changes preserved 30,737,920 FP32 values across 24 shapes. Specializing for full blocks took 3.1% longer with 1,024 queries and 16K keys, and 4.0% longer with 512 queries and 32K keys. Changing loop unrolling or storing converted queries moved these two timings by at most 0.5%. | Retain packed attention. |

### Full-model checks for the vector option

The [batch-size screen](../evidence/qwen4/metalport-batches.json) ran five fresh 16K requests using the vector build. All matched the same 192 stock IDs and text. With 2,048-token microbatches we saw 920 and 900 tokens/s before and after the sweep. Disabling checkpoints gave 919 tokens/s. With checkpoints off, increasing the microbatch to 3,072 or 4,096 gave 903 or 884 tokens/s respectively. These are single requests. The default batch settings stay unchanged.

The [installed CLI benchmark](../evidence/qwen4/metalport-vector-16k.json) ran the vector build first, followed by a fresh stock control. Median throughput was **881.84 vs 447.61 tokens/s**. Time to first token was **18.60 vs 36.61 seconds**. All four responses, including the warmup, matched stock and the packed run. A CPU build overlapped part of the first vector trial. With a separate control and overlapping timings, these data do not establish an advantage over packed. The vector path stays opt-in.

To repeat the full-model check with the installed package, run

```sh
metalport gguf benchmark --backend "$backend" --model "$model" \
  --variant vector --length 16384 --optimized-first --output vector-16k.json
```

### Reproduce the kernel tests

Run from a checkout with the variables above. Use a new directory for each sweep. The scripts build independent libraries, including a staged control. A failed candidate remains in the JSON report and is excluded from the timing summary.

```sh
work="$(mktemp -d)"
screen_gguf_kernels() {
  python -m "validation.gguf.build_$1" --source "$src" --release "$release" --out "$work/$2" &&
  python -m validation.gguf.screen_schedules "$2" "$work/$2" "$work/$2.json"
}

screen_gguf_kernels recurrent_v13 recurrent
screen_gguf_kernels experts_v14 experts
screen_gguf_kernels streams_v15 streams
screen_gguf_kernels dense_v16 dense
screen_gguf_kernels attention_v17 attention

python -m validation.gguf.long_prompt_screen \
  --server "$work/recurrent/vector/llama-server" --model "$model" \
  --reference results-16k.json --output "$work/batches.json"
```
