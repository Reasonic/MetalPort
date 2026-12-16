# Paged KV and indexed attention

[Raw data](../../evidence/round36/results.json) · [Independent references and rejection tests](../../tests/test_paged_attention.py)

Use the [round 22 Qwen cache](../round22/README.md) and [previous runtime](../../evidence/round35/results.json) at `.cache/round36/before/metalport`. The harness projects seeded hidden states through the first pretrained attention layer. The tests follow the [FlashAttention 2.8.3 interface](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/flash_attn/flash_attn_interface.py) for pages and rotary positions. Sparse CSR is an explicit MetalPort API.

```sh
mkdir -p outputs/round36 evidence/round36
export PYTORCH_ENABLE_MPS_FALLBACK=0
PYTHONPATH=.cache/round36/before python -B validation/round36/measure.py before
for mode in source dynamic; do
  PYTHONPATH=. python -B validation/round36/measure.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round36/tests.log 2>&1
python -B validation/round36/score.py
```

The historical scorer checks the test count. Times are ordered control then candidate and alternate over six calls after warmup. The paged test writes the same suffix each time and the control already has the rotated keys. Sparse tests compare identical selected positions using dense masks and compact blocks. Memory is a separate sample of additional live MPS tensor bytes at PyTorch dispatch boundaries. It excludes preloaded inputs, driver memory and internal transient peaks.
