# Shared attention cache reads

[Performance report](../../PERFORMANCE.md#shared-attention-cache-reads) · [GPU tests](../../tests/test_cache_layouts.py) · [Community command](../../benchmarks/community/README.md)

Run the scripts from a full checkout with Python 3.13, PyTorch 2.9.1 and MetalPort installed. Use Transformers 4.57.3 for the model tests. Prepare Qwen with `python fetch_ports.py qwen` and SmolLM with [the transfer fetcher](../../benchmarks/transfer/README.md#reproduce). The scripts verify both weight digests. No downloads happen during timing. Each output path must be new.

```sh
set -e
mkdir -p outputs/cache-layout
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
python validation/round124/layouts.py outputs/cache-layout/layouts.json
python validation/round124/models.py outputs/cache-layout/models.json
for n in 1 2 3; do
    python -m metalport benchmark --decode --output "outputs/cache-layout/local-$n.json"
done
```

## Which code is being compared?

- [Cache measurements](../../evidence/round124/layouts.json) use the same MetalPort build and identical inputs within each pair. Independent mode disables both ways of sharing reads. Shared mode uses the default selection. Copy mode makes both cache tensors contiguous inside the timer and uses the default selection. It measures the cost of repacking a view on every call. The harness alternates order for 12 rounds, discards two warmup rounds and divides each synchronized batch of eight calls by eight. Ratios use the median time for each path, then the median across shapes. Every measured result is checked for exact equality with the first independent result. An independent CPU FP64 reference computes each KV group separately. The relative L2 limits are 0.001 for FP16 and 0.004 for BF16.
- [Model measurements](../../evidence/round124/models.json) compare independent and shared heads in the same source-mode runner using pretrained weights and seeded token IDs. A single prefill and cache cloning are outside the timer. Eight greedy decode steps run in each trial. Reported times use eight alternating pairs after two warmups. Every path must dispatch all layer calls to the Metal kernel and produce the same hash of logits and newly appended keys and values. This measures equivalence on a fixed input, not natural-language quality.
- [Native MPS measurements](../../evidence/round124/repeats.json) use the optional community decode test in three new processes. Each compares the same FP16 grouped PyTorch SDPA call with and without MetalPort dynamic placement. The mask is visible to both paths. A single query can see every key. Four queries use a causal mask aligned to the end of the prefix. The test excludes allocation of inputs, device transfers and verification. It checks every result against a CPU FP64 reference with a 0.001 relative L2 limit. Native and MetalPort outputs can differ within tolerance. We report the median of the three process medians.

An earlier exploratory test of native **unmasked** MPS returned a nonfinite result for one query, 16 query heads and four KV heads at 4,096 keys. That run is excluded. No timing from the masked test is presented as the performance of the unmasked path.
