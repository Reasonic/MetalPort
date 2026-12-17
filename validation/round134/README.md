# Unseen model and kernel tests on Apple M5

We compared the v0.32 wheel with a 0.33 development wheel on one 10-core M5 with 32 GiB and PyTorch 2.9.1. Both used the same inputs with automatic MPS CPU fallback disabled. The models use CUDA-dependent execution paths in these tests. Several also provide their own portable implementations, which supply the controls.

## Transformers

[One of eight configurations passed before](../../evidence/round134/before.json). [All eight passed after](../../evidence/round134/after.json). All seven initial failures were at the mask factory. The adapter now compiles the composed mask in logical cache coordinates and handles soft caps and sink logits. The attention backend received 104 calls. The original Transformers 4.57.3 modules and downloaded weights were unchanged.

| Input | Weights | What the test covers | Largest relative L2 error |
| --- | --- | --- | ---: |
| [LiquidAI LFM2](https://huggingface.co/LiquidAI/LFM2-350M) | 354.5M | Hybrid convolution and attention, prefill and two decode steps. Already passed on v0.32. | 3.80e-6 |
| [Microsoft Harrier](https://huggingface.co/microsoft/harrier-oss-v1-270m) | 268.1M | Embedding backbone with 18 full-attention layers | 8.28e-6 |
| [EmbeddingGemma](https://huggingface.co/unsloth/embeddinggemma-300m) | 302.9M | Bidirectional attention across the 512-token window at 519 tokens | 8.46e-6 |
| [Gemma 2](https://huggingface.co/axolotl-ai-co/gemma-2-33M) | Small 33.2M checkpoint | Alternating sliding and global attention, score cap and a decode crossing the window | 6.36e-7 |
| [Tiny Mistral](https://huggingface.co/axolotl-ai-co/tiny-mistral-25m) | Small 37.2M checkpoint | Grouped-query attention and cached three-token update | 1.06e-6 |
| StarCoder2 | Initialized, 625K | Sliding window of 16 and cached continuation | 3.89e-7 |
| GPT-OSS | Initialized, 1.68M | Mixture of experts, sliding window and per-head sink logits | 4.15e-7 |
| Bidirectional Gemma 3 | Initialized, 689K | Union of causal and bidirectional visibility | 5.18e-7 |

[The harness](models.py) requests `flash_attention_2` under compiler mode and uses eager PyTorch on the same MPS device as its FP32 control. It compares all returned embedding vectors or up to five logit positions per chunk using deterministic token IDs. Each output must be finite and below 3e-4 relative L2. The highest logit matched at all 48 positions across the five decoder configurations. This measures agreement on supplied token sequences. It does not assess language quality, retrieval accuracy, or the full-size GPT-OSS checkpoint. The two embedding models use the Transformer backbone only.

## CUDA and Triton

[All five additional entries failed before](../../evidence/round134/mod-before.json) and [all five passed after](../../evidence/round134/mod-after.json). These are component tests, separate from whole-model forwards.

- [EccoMamba](https://github.com/Biowust/EccoMamba) and [DehazeSNN](https://github.com/HaoranLiu507/DehazeSNN) use CuPy kernels with PyTorch tensor pointers and a current-stream wrapper. The shift and spiking layers matched independent tensor operations exactly in 16 runs. EccoMamba's reference uses the upstream PyTorch shift helper.
- [ASSANet](https://github.com/sunny2109/ASSANet) generated convolution weights inside the original dynamic depthwise layer. Four cases matched a CPU convolution and unfold control within 2.87e-6 absolute error.
- [Discrete diffusion](https://github.com/arseniivanov/discrete_diffusion) supplied two Triton normalization kernels, one with a gated residual. The test calls the extracted, unchanged JIT definitions directly. Widths 117, 128 and 1,031 exercise partial blocks, full blocks and multi-pass reductions. The maximum absolute difference from PyTorch was below 1.91e-6. The rest of the diffusion model was outside this test.

EmbeddingGemma and ASSANet were reserved until after the first set of failures was fixed. Both passed on their first run with the updated backend. The original examples informed development, so the overall pass rate is specific to this set.

## Attention cache coverage

[All 192 combinations](../../evidence/round134/cache.json) pass an independent CPU FP64 calculation. The matrix crosses three shared-storage layouts, dense or paged storage, two partial rotary conventions, causal or two-sided visibility, optional score caps, optional ALiBi and both return modes. The test appends four tokens starting at position 255. It checks the output, natural-log normalizer when requested, whole cache and a guard plane. The maximum absolute error across them is below 5.43e-7. All 192 used direct physical reads, including 128 strided reads.

[Gradient checks](../../evidence/round134/gradients.json) cover 54 comparisons. [Additional tests](../../tests/test_compiler_composition.py) cover wider gradients, long query indices, overlapping writes, invalid scalar metadata, byte tensor bindings, LLVM register permutations and queue identity. The new PyTorch extension tests use generated wrappers. No unseen third-party extension package was built for U03.

## Cache memory and latency

[The v0.32 wheel](../../evidence/round134/storage-before.json) and [the development wheel](../../evidence/round134/storage-after.json) ran the same one-token FP32 append to a transposed KV cache. The page table reverses physical pages of 256 tokens. There are eight query heads, two KV heads and 128 features. Each entry shows the median of 15 synchronized calls after warmup. The SHA-256 of the output and log-sum-exp matched across versions at every length.

| Prefix tokens | v0.32 | 0.33 development | Speedup | Extra KV data avoided |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 2.909 ms | 1.285 ms | 2.26× | 8.0 MiB |
| 8,192 | 2.586 ms | 1.137 ms | 2.28× | 16.0 MiB |
| 16,384 | 3.884 ms | 1.731 ms | 2.24× | 32.0 MiB |
| 32,512 | 5.810 ms | 3.074 ms | 1.89× | 63.5 MiB |

[The probe](storage.py) compares the underlying storage addresses passed to the split attention launch against both original cache buffers. The new kernel reads both in place at all four lengths. The final column counts the extra K and V buffers passed to the old launch. It excludes scratch space, the token being appended in the new path and allocator overhead. These are single-operation timings and storage measurements. They do not estimate peak memory or end-to-end generation speed.

## Reproduce

Run `python3 validation/round134/verify.py` from a checkout with Python 3.11 or newer to [check the recorded results](verify.py) without a GPU or downloads. This checks the complete matrix, reported errors, cache storage use and paired hashes. The commands below rerun the workloads.

Check the terms of the five [pinned checkpoints](models.json) and review the [pinned upstream code](modules.json) before running it. The fetcher verifies SHA-256 hashes and downloads approximately 2.6 GB. The Transformers paths use local safetensors only. For the Triton cases, configure a trusted Linux worker with Triton 3.5.1 and a copy of [triton_export.py](../../metalport/compiler/triton_export.py). The worker reads a request on stdin. No model inputs are sent to it. The measured runs used a local container with networking disabled.

```sh
python -m pip install 'torch==2.9.1' 'transformers==4.57.3' 'timm==1.0.22' einops '.[compiler,cuda-source]'
python validation/round134/fetch.py
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
python -m validation.round134.models models.json
python -m validation.round134.modules modules.json /path/to/triton-worker
python -m validation.round134.cache cache.json
python -m validation.round134.storage storage.json
python -m validation.round133.attention gradients.json
python -m unittest discover -s tests -p 'test_compiler_composition.py'
```

For the existing [400-case suite](../../benchmarks/compatibility/README.md) use seed 134032. See [the compatibility report](../../evidence/round134/compatibility.json), [test counts](../../evidence/round134/validation.json), [the M5 benchmark](../../evidence/round134/m5.md) and [the Qwen generation check](../../evidence/round134/generate.json).
