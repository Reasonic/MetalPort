# First use of packed weights on M5

[Results](../../PERFORMANCE.md#checking-packed-weights-in-batches) · [Comparison script](compare.py) · [Regression tests](../../tests/test_linear_cache.py)

## Reproduce

Start in a trusted checkout with the [v0.28 tag](https://github.com/Reasonic/MetalPort/tree/v0.28). Use the Python 3.13 environment and pinned weights from the [weight packing guide](../round129/README.md). Fetch only the models you want to test. Run from the repository root and pick fresh output names.

```sh
set -e
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
mkdir -p outputs/startup/v028
git show v0.28:metalport/linear_cache.py > outputs/startup/v028/linear_cache.py
git show v0.28:metalport/linear_cache.metal > outputs/startup/v028/linear_cache.metal
python -m unittest discover -s tests -p test_linear_cache.py
for model in qwen qwen3 llama gemma
do
  python validation/round130/compare.py "$model" outputs/startup/v028 "outputs/startup/$model.json"
done
```

The script checks both baseline files against the SHA-256 hashes of the release wheel before importing the old implementation. Both weight caches run with the same placement code, PyTorch version, model instance, starting tokens and attention implementation. Qwen2.5, Qwen3 and TinyLlama use the compiler and KV reservation. Gemma 3 uses native SDPA without cache reservation to isolate weight packing on a sliding-window model.

## Reading the results

One warmup precedes six rounds covering each ordering of native MPS, v0.28 packing and batched checks. Every timed run makes eight greedy predictions from its own copy of the same prompt cache. The device synchronizes before and after the loop.

- **Fresh** starts with an empty weight cache. Timing includes packing, validating each projection and the first reuse. It excludes loading, initial shader compilation, tokenization, prompt processing and copying the starting KV cache.
- **Warm** repeats the same eight predictions immediately with the packed weights still resident. The prompt cache is reset between runs. Native MPS uses no weight cache.
- **Quality** requires finite logits, the same top tokens as native MPS and relative logit error below 0.0001. Each path must reproduce the recorded [v0.28](../../evidence/round129) logit hash from its corresponding implementation. The first and final rounds also check complete visible KV cache hashes. A second prompt runs from prefill for 64 predictions, comparing every logit, token and final cache byte with packing off, packing on and the published results. The second prompt starts with an empty weight cache here. The v0.28 report reused weights, so the number of calls using an already packed matrix can differ.

## How validation works

The first call for each eligible matrix returns PyTorch's output. A Metal pass checks whether any discarded weight bit is nonzero and flags nonfinite or subnormal weights. A second pass compares the packed projection bit for bit with PyTorch and flags nonfinite output. Each matrix gets its own status word. MetalPort reads up to 256 decisions together at the first reuse, when the batch fills, under cache budget pressure or at session exit. A rejected matrix stays on PyTorch. Entries changed or released before verification cannot be reused. This reduces CPU waits while keeping the first-call checks.

## Package checks

The source and installed wheel each passed 616 tests and [400 compiler cases](../../evidence/round130/compatibility.json) with seed 130028 and implicit MPS fallback disabled. The [installed CLI](../../evidence/round130/generate.json) matched all 32 tokens and the complete v0.28 logits hash using the [same generation script](../round129/generate.py). It read one batch of checks for 97 projections. The [default benchmark](../../evidence/round130/m5.md) reproduced the v0.28 FastWan video hash.
