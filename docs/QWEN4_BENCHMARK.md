# Qwen4-35B-A3B on Apple M5 and NVIDIA GPUs

On a MacBook Pro with a 10-core M5 GPU and 32 GB of unified memory, Qwen4 generated **36.49 tokens/s at 4K** and **35.74 tokens/s at 16K** with UD-IQ4_XS. The biggest delay was reading the longer prompt. The M5 took 35.27 seconds to produce the first token and about another 5.34 seconds to finish.

These tests measure **native llama.cpp** on Metal and CUDA. No MetalPort code ran during inference. The results compare complete systems and cannot isolate CUDA overhead.

The [packed sparse attention experiment](QWEN4_SPARSE.md) reached **894.3 prompt tokens/s at 16K** and **867.8 at 32K** on a modified Metal library. The cross-platform results below use the official release. See the [first grouped sparse attention experiment](QWEN4_PREFILL.md) for the earlier implementation.

The [GPU profiling follow-up](QWEN4_STAGING.md) measures staged expert activations and fused sigmoid gates against that modified library.

The [dense projection and attention follow-up](QWEN4_LOCALITY.md) checks Q8 loading and query scheduling on two long prompts. Gains depended on mask layout and run order.

The [joint Q5 and attention experiment](QWEN4_JOINT.md) measured 888 tokens/s at 16K and 887 at 32K. The small changes went in opposite directions across prompts.

See the [first ten M5 tuning trials](QWEN4_IQ4_TUNING.md) and [twenty more trials](QWEN4_20_ROUNDS.md) for faster generation with a prediction head and reuse across questions. Keep the plain results below for comparisons with the NVIDIA runs, which had speculative decoding disabled.

## UD-IQ4_XS single-request results

We ran the M5 locally on 18 December 2026. [SwissGPU published the NVIDIA results](https://www.swissgpu.ch/news/qwen-4-35b-a3b-benchmarks) on 7 December. Both tests used [llama.cpp b13044](https://github.com/ggml-org/llama.cpp/releases/tag/b13044) and the same [Unsloth UD-IQ4_XS snapshot](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-IQ4_XS). Every measured request produced 192 tokens.

| Input tokens | GPU | Prompt tokens/s | First token | Generation tokens/s | Total time |
|---:|---|---:|---:|---:|---:|
| 4,096 | Apple M5 | 585.93 | 6.99 s | 36.49 | 12.23 s |
| 4,096 | RTX 4090 | 7,817 | 0.60 s | 143.35 | 1.93 s |
| 4,096 | RTX 5090 | 9,937 | 0.44 s | 197.53 | 1.41 s |
| 16,384 | Apple M5 | 464.55 | 35.27 s | 35.74 | 40.61 s |
| 16,384 | RTX 4090 | 8,379 | 2.20 s | 140.11 | 3.56 s |
| 16,384 | RTX 5090 | 9,703 | 1.80 s | 193.48 | 2.79 s |

At both lengths the 4090 generated about **3.9×** as many tokens per second as the M5 and the 5090 about **5.4×**. At 16K the NVIDIA systems processed the prompt **18.0×** and **20.9×** as fast respectively. That explains why the M5 took **11.4×** and **14.6×** as long to complete the full request. For repeated questions about one document, [reusing the shared prompt](QWEN4_TUNING.md) is worth testing. This comparison measures fresh prompts only.

### What matched

Both tests used one request at a time, an 18,432-token context, Flash Attention, a CPU-mapped n-gram table, greedy generation, no prompt reuse and no speculative decoding. Each input length had one warmup followed by three measured requests. Each column gives its own median. The local client timed the first streamed token and the complete response. llama.cpp reported prompt and generation throughput. The M5 server took 13.97 seconds to start, excluded from the table.

SwissGPU described the synthetic order-analysis task without publishing the exact input. We generated our own order rows and matched the input token counts. The [raw M5 samples](../evidence/qwen4/iq4-orders.json) show identical output text hashes across repeats at each length. No cross-device output or quality comparison was possible.

The [M5 server log excerpt](../evidence/qwen4/iq4-placement.txt) confirms that Metal handled all 42 layers and the KV cache. The 10,986.57 MiB embedding table used lazy CPU mapping. macOS reported about 13 GB of system-wide swap in use at the end of the run. This snapshot cannot establish how much swapping occurred during inference or how it affected latency.

### Running the 4K and 16K test

Download both UD-IQ4_XS shards (32.04 GB total) and extract the b13044 release for your platform. From the repository root, adjust the two paths below. The [runner](../validation/gguf/orders.py) uses Python 3.11+ and the standard library. Choose a fresh output filename for each run. It also writes a server log beside the JSON file.

```bash
python3 -m validation.gguf.orders \
    --model ./Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --server ./llama-b13044/llama-server --cpu-ple --out ./orders.json
```

SHA-256 checksums for the Mac run

```text
ee75f05c618b39399ce0be6c9b91595f08c1f99b8cae276216997b22cd1c4c34  llama-b13044-bin-macos-arm64.tar.gz
9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832  Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4  Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
```

## UD-IQ1_S synthetic throughput

This earlier test from 16 December 2026 used a smaller quantization and a different build. Its generation rates are separate from the 192-token request results above. [Follow-up tests](QWEN4_TUNING.md) cover speculative decoding, microbatch size and shared documents.

The local and public tests use the [Unsloth UD-IQ1_S quantization](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-IQ1_S). Each column is a separate llama-bench test. The first two measure processing a prompt of the stated length. The last measures generating 128 tokens from an empty context. The results exclude startup, model loading and warmup. They do not measure chat latency or output quality.

| System | Prompt 512 | Prompt 4,096 | Generate 128 | Generation vs M5 |
|---|---:|---:|---:|---:|
| [M5, local](../evidence/qwen4/fp16.json) | 793.52 | 649.29 | 47.28 | 1.00× |
| [NVIDIA GB10](https://huggingface.co/unbloat-ai/Qwen4-35B-A3B-GGUF) | 2,290.89 | 2,348.08 | 82.83 | 1.75× |
| [RTX 5060 Ti 16 GB](https://huggingface.co/unbloat-ai/Qwen4-35B-A3B-GGUF) | 1,985.27 | 2,200.05 | 104.63 | 2.21× |
| [RTX 5090 32 GB](https://huggingface.co/unbloat-ai/Qwen4-35B-A3B-GGUF) | 4,557.84 | 4,973.85 | 215.09 | 4.55× |
| [NVIDIA B200](https://unsloth.ai/docs/models/qwen4) | — | 6,887 | 168.20 | 3.56× |

All ratios divide the published rate by the same local FP16 KV cache baseline. The RTX 5090 processed the 4,096-token prompt **7.66×** as fast as the M5. Its advantage was smaller during generation.

Unbloat reports llama.cpp commit `0a06981`, matching the local build. We used its Unsloth rows and the three llama-bench columns, excluding separate CLI and speculative decoding results. The 5090 used CPU placement for the embedding table. The 5060 Ti setup lists an 8-bit KV cache and the GB10 setup lists full GPU placement. Unsloth measured the B200 separately with Flash Attention, CPU embedding table and five repeats. Exact NVIDIA weight checksums, cache settings for every test and the B200 build were unavailable. These ratios compare systems and software configurations. They cannot isolate hardware or CUDA overhead.

### Local controls

The M5 sustained **45.24 tokens/s** with 4,096 tokens already in context, down 4.3% from the empty-context rate. Only generation was timed in this test. The runner reused the populated context for repeats two and three.

| Local run | Repeats | Prompt 512 | Prompt 4,096 | Generate 128 | Total process time |
|---|---:|---:|---:|---:|---:|
| [FP16 KV, lazy loading](../evidence/qwen4/fp16.json) | 3 | 793.52 ± 3.80 | 649.29 ± 0.33 | 47.28 ± 0.03 | 47.24 s |
| [Q8 KV, lazy loading](../evidence/qwen4/q8.json) | 3 | 799.11 ± 3.11 | 642.08 ± 0.46 | 46.92 ± 0.21 | 37.11 s |
| [FP16 KV, lazy loading off](../evidence/qwen4/fp16-no-lazy.json) | 5 | 753.86 ± 12.29 | 645.39 ± 1.44 | 46.85 ± 0.16 | 64.24 s |
| [FP16 KV, 4,096 prior tokens](../evidence/qwen4/fp16-depth4096.json) | 3 | — | — | 45.24 ± 0.61 | 15.43 s |

Values are means ± sample standard deviations in tokens/s, verified against the raw nanosecond samples. Total process time includes loading, warmup and all repeats. It varies with the number of tests and filesystem cache state. Runs were sequential in table order. The small differences between settings may reflect run order or thermal variation. Using the M5 Q8 KV result as the denominator gives the 5060 Ti a 2.23× generation advantage.

### Reproduction

Download both UD-IQ1_S GGUF shards linked above and the [b13005 macOS ARM64 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13005). Place the shards alongside the extracted `llama-b13005` directory. The local run verified the following SHA-256 hashes before use.

```text
1b43829e91fe87382ca151df535d5c9e559f815bdfd04366b9e4cc11bccd2eaa  llama-b13005-bin-macos-arm64.tar.gz
4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee  Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4  Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf
```

```bash
model=Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
run_qwen4_benchmark() {
    ./llama-b13005/llama-bench -m "$model" -ngl 99 -o json -v --progress \
        -ot per_layer_token_embd=CPU -fa on -lm mmap "$@"
}
run_qwen4_benchmark -p 512,4096 -n 128 -r 3 -lzm on > fp16.json
run_qwen4_benchmark -p 512,4096 -n 128 -r 3 -lzm on -ctk q8_0 -ctv q8_0 > q8.json
run_qwen4_benchmark -p 512,4096 -n 128 -r 5 -lzm off > fp16-no-lazy.json
run_qwen4_benchmark -p 0 -n 128 -d 4096 -r 3 -lzm on > fp16-depth4096.json
```

All four logs reported 42/42 layers offloaded to the GPU, Metal KV buffers and Flash Attention enabled. The per-layer embedding table occupied a separate 10,986.57 MiB CPU mapping. Model weights were unchanged. FP16 and Q8 describe the KV cache only.
