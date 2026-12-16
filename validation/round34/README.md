# Quantized nanoGPT transfer

[Measurements](../../evidence/round34/results.json) · [Control functions](reference.py) · [Negative and outlier checks](../../tests/test_quantized.py)

Put the official [bitsandbytes 0.48.2 archive](https://codeload.github.com/bitsandbytes-foundation/bitsandbytes/tar.gz/refs/tags/0.48.2) at `.cache/round34/bnb.tgz`. Reuse the [six-model cache](../../REAL_MODELS.md) and [prior package](../../evidence/round33/results.json) in `.cache/round34/before/metalport`. The harness pins source, checkpoint and archive SHA-256, restricts loading to weights and extracts selected pure Torch reference functions. No native bitsandbytes library is installed.

```sh
mkdir -p outputs/round34 evidence/round34
export PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONPATH=.
python -B validation/round34/pack.py
for mode in cpu dynamic source; do
  python -B validation/round34/run.py "$mode"
done
for mode in source dynamic; do
  python -B validation/round34/bench.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round34/tests.log 2>&1
python -B validation/round34/score.py
```

The runner explicitly replaces the 24 internal linear projections in memory. Embeddings, the tied output head and normalization remain FP32. The two prompts use fixed token IDs. Each produces 12 greedy tokens. The four-bit CPU controls use the serialized codebook, including the canonical FP4 values in place of the rounded default CPU table. NF4 uses nested scales. INT8 controls use the official row quantizer with a threshold of 3, integer CPU products, scale correction and outlier columns added back. This is a compatibility test of the stored format and model inference. It does not run the official CUDA quantizer. The [alternating benchmark](bench.py) compares two INT8 outlier implementations on the same ten-token input. The scorer expects the historical suite size.
