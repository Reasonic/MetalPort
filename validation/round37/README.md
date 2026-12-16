# Indexed reduction and sparse convolution

[Raw results](../../evidence/round37/results.json) · [Tests](../../tests/test_indexed.py)

Use the local FCGF source point cloud in `.cache/fcgf/src.npy`. The [probe](measure.py) pins its SHA-256. The [torch-scatter 2.1.2 interface](https://github.com/rusty1s/pytorch_scatter/blob/2.1.2/torch_scatter/scatter.py) defines the call conventions. The previous runtime belongs in `.cache/round37/before/metalport`. Run on the M5 with the same historical test count for scoring.

```sh
mkdir -p outputs/round37 evidence/round37
export PYTORCH_ENABLE_MPS_FALLBACK=0
PYTHONPATH=.cache/round37/before python -B validation/round37/measure.py before
for mode in source dynamic; do
  PYTHONPATH=. python -B validation/round37/measure.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round37/tests.log 2>&1
python -B validation/round37/score.py
```

For each mode the harness measures eight calls after one warmup, first with ordinary settings and then deterministic algorithms. The mean uses the ordered kernel. CPU checks use FP64 accumulation and an independent coordinate dictionary. The sparse convolution uses seeded weights on real pooled coordinates.
