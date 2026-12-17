# M5 attention experiments

[Results](../../PERFORMANCE.md#dense-attention-and-long-context-generation) · [Regression tests](../../tests/test_attention_routes.py) · [Quick benchmark](../../benchmarks/community/README.md)

## Reproduce

Use the repository root in a Python 3.13 virtual environment on Apple silicon. Run each experiment in its own process. The first three commands after setup use synthetic inputs. The model runs use pinned safetensors, with about 3.1 GB of downloads. Review model terms before fetching.

```sh
set -e
python -m pip install 'torch==2.9.1' 'transformers==4.57.3' 'tokenizers==0.22.1' 'numpy==2.2.6' '.[compiler]'
mkdir -p outputs/attention
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
python validation/round125/fp32.py outputs/attention/fp32.json
python validation/round126/dense.py outputs/attention/dense.json
python validation/round126/attention.py outputs/attention/attention.json
python fetch_ports.py qwen gpt2 qwen3
python validation/round126/decode.py outputs/attention/decode.json
python validation/round125/models.py outputs/attention/models.json
```

All scripts require assertions and fresh output paths. The earlier build in the comparisons was a locally tested intermediate wheel with runtime hash starting `43fe66fc91`. The optimized runtime starts with `305e2dc994`. This matches the v0.25 wheel, verified after updating the package version. The earlier JSON reports preserve the measurements. Use the current checkout to reproduce the native versus current comparisons.

## How to interpret the numbers

- [Dense FP32](../../evidence/round126/fp32.json) uses the [same protocol](../round125/README.md) as the previous build. It includes input and output transposes in the native path. [Layout checks](dense.py) time PyTorch SDPA directly, with and without dynamic placement. They cover contiguous heads and slices from interleaved token storage. They compare the final result of every trial to the native output exactly.
- [Grouped attention](attention.py) measures 20 cases in six alternating trials of 15 synchronized calls after three warmups. Each row gives batch, queries, keys, query heads, KV heads and head width. The FlashAttention adapter includes dynamic placement. The compiled rows isolate the Transformers backend's inner call and output layout. The native route uses PyTorch SDPA and prebuilt visibility masks. Single-query FP32 uses no mask when every key is visible. FP16 keeps an all-valid mask because repeated unmasked calls on PyTorch 2.9.1 MPS failed the CPU accuracy check. Every timed output must pass the relative L2 threshold against CPU FP64, below 0.001 for FP16 and 0.00001 for FP32.
- [Long-context generation](decode.py) uses the same pretrained Qwen2.5-0.5B-Instruct weights in FP32, native SDPA and the Transformers FlashAttention 2 compiler path. Each trial copies the same native cache with 4,096 prompt tokens, then feeds one fixed token and produces eight predictions greedily. Timing includes every layer, cache updates and token choices. It excludes loading, prefill and copying the starting cache. The paths alternate order, with two warmups and eight measured trials per path. The script checks every top token and a relative logit error below 0.0001 against the first native run. It also checks repeated logit hashes within each path.
- [Padded inference](../../evidence/round126/models.json) repeats the [GPT-2 and Qwen3 checks](../round125/README.md) with CPU eager references. Those timings include prefill. They cannot be compared directly with warm-cache Qwen2.5 timings.
- FastWan uses the separate MLX attention implementation. Its render in the [community report](../../evidence/round126/m5.md) is a regression check. These PyTorch changes do not accelerate the MLX kernels.
