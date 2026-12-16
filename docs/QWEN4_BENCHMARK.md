# Qwen4-35B-A3B on Apple M5 and NVIDIA GPUs

[Follow-up tests](QWEN4_TUNING.md) cover speculative decoding, microbatch size and reusing the same document across questions. These request-level tests include a second model and exact token checks.

Measured 16 December 2026 on a MacBook Pro with a 10-core M5 GPU and 32 GB of unified memory. This is a **native llama.cpp Metal baseline**. It provides a target for future MetalPort work. No MetalPort code ran in the benchmark.

## Throughput in tokens per second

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

[SwissGPU](https://www.swissgpu.ch/news/qwen-4-35b-a3b-benchmarks) reports 143.35 tokens/s on the RTX 4090 and 197.53 on the RTX 5090 for a 4,096-token prompt with up to 192 output tokens. That test used higher-precision UD-IQ4_XS, llama.cpp b13044 and a request-level benchmark. It is excluded from the ratios. The 32.04 GB checkpoint exceeded the available local disk space.

## Local controls

The M5 sustained **45.24 tokens/s** with 4,096 tokens already in context, down 4.3% from the empty-context rate. Only generation was timed in this test. The runner reused the populated context for repeats two and three.

| Local run | Repeats | Prompt 512 | Prompt 4,096 | Generate 128 | Total process time |
|---|---:|---:|---:|---:|---:|
| [FP16 KV, lazy loading](../evidence/qwen4/fp16.json) | 3 | 793.52 ± 3.80 | 649.29 ± 0.33 | 47.28 ± 0.03 | 47.24 s |
| [Q8 KV, lazy loading](../evidence/qwen4/q8.json) | 3 | 799.11 ± 3.11 | 642.08 ± 0.46 | 46.92 ± 0.21 | 37.11 s |
| [FP16 KV, lazy loading off](../evidence/qwen4/fp16-no-lazy.json) | 5 | 753.86 ± 12.29 | 645.39 ± 1.44 | 46.85 ± 0.16 | 64.24 s |
| [FP16 KV, 4,096 prior tokens](../evidence/qwen4/fp16-depth4096.json) | 3 | — | — | 45.24 ± 0.61 | 15.43 s |

Values are means ± sample standard deviations in tokens/s, verified against the raw nanosecond samples. Total process time includes loading, warmup and all repeats. It varies with the number of tests and filesystem cache state. Runs were sequential in table order. The small differences between settings may reflect run order or thermal variation. Using the M5 Q8 KV result as the denominator gives the 5060 Ti a 2.23× generation advantage.

## Reproduction

Download both GGUF shards linked above and the [b13005 macOS ARM64 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13005). Place the shards alongside the extracted `llama-b13005` directory. The local run verified the following SHA-256 hashes before use.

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
