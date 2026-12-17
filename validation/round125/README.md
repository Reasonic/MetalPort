# Dense attention and padded model batches

[Report](../../PERFORMANCE.md#fp32-attention-overhead-and-padded-generation) · [Pretrained tests](models.py) · [FP32 microbenchmark](fp32.py) · [Regression tests](../../tests/test_placed_attention.py)

## Run locally

Start from the repository root in a fresh Python 3.13 virtual environment on Apple silicon. The fetcher verifies pinned configurations, tokenizer files and safetensors for [GPT-2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) and [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). Allow about 2.1 GB for model files. Review the model terms before downloading.

```sh
set -e
python -m pip install 'torch==2.9.1' 'transformers==4.57.3' 'tokenizers==0.22.1' 'numpy==2.2.6' '.[compiler]'
python fetch_ports.py gpt2 qwen3
mkdir -p outputs/round125
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
python validation/round125/models.py outputs/round125/paired-models.json
python validation/round125/models.py --reverse outputs/round125/paired-models-reversed.json
python validation/round125/fp32.py outputs/round125/current.json
```

For the earlier runtime, install the v0.24 package in a separate environment and run the current `fp32.py` from that environment with `PYTHONPATH` unset. Confirm the runtime hash matches the [earlier record](../../evidence/round125/fp32-before.json). Each script requires assertions enabled and a fresh output path.

## Interpretation

The FP32 benchmark rotates the order of native attention, dynamic compatibility and the adapter alone. It uses batch one, eight heads of width 64, no mask, and the same seeded tensors in all paths. Each trial uses three warmups and 21 timed calls. Each call includes transposes, contiguous output and GPU synchronization. This measures overhead on standard dense attention. The [grouped decode test](../round124/README.md) uses a different data type, cache and kernel.

The [model test](../../evidence/round125/models.json) runs the original Transformers classes and pretrained checkpoints. A CPU eager call supplies the reference. MetalPort loads each checkpoint with the compiler, CUDA placement and the explicit FP32 option. The native comparison loads the same weights directly in FP32. All paths use position IDs derived from the same attention mask.

The padded batches contain prompts of 8, 17 and 25 tokens. The left-padded case includes four incremental steps for each prompt. The other cases stop after prefill. Each reported time is the median of seven warm calls. The [second run](../../evidence/round125/models-reversed.json) uses a fresh process and times MetalPort first. The timer includes position preparation, model execution and cache updates, with synchronized boundaries. Loading, tokenization and CPU verification are outside it. We compare logits and top token IDs at live positions on the first and last forward pass.

Padding support is for a standard causal mask plus a boolean batch-by-key visibility tensor in Transformers 4.57.3. Custom mask functions, packed documents and sliding windows are outside this path. The models can also run without CUDA by requesting a portable backend. These tests specifically exercise their FlashAttention 2 request on MetalPort.
