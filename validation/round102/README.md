# Multimodal rotary sections

[Measurements](../../evidence/round102/results.json) · [Report](../../PERFORMANCE.md#multimodal-rotary-sections) · [Runtime checks](../../tests/test_pair_rows.py)

Use the round 101 snapshot under .cache/round102/before/metalport and the [competitors](../round20/README.md). This test imports the complete unmodified operator file including the original Python launch wrappers. It skips package initialization.
```sh
set -e
mkdir -p outputs/round102 evidence/round102 .cache/round48/liger/src/liger_kernel/ops
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
curl -fsSL https://raw.githubusercontent.com/linkedin/Liger-Kernel/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/qwen2vl_mrope.py -o .cache/round48/liger/src/liger_kernel/ops/qwen2vl_mrope.py
PYTHONPATH=.cache/round102/before python -B validation/round102/measure.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round102/measure.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round102/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round102/package/wheels
python -B -m zipfile -e .cache/round102/package/wheels/metalport-*.whl .cache/round102/unpacked
PYTHONPATH=.cache/round102/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round102/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round102/wheel-tests.log 2>&1
python -B validation/round102/score.py
```

The [probe](measure.py) uses synthetic pairs and independent complex FP64 reference calculations. Only the first half of each of the three phase tables is active. Independent random values in the second halves expose unintended reads. Forwards call the upstream Function and inverse tests use the explicit backward wrapper. Five synchronized warm samples per path follow one first call. Mutations of indexing, masks, control flow and head identity must fail. Changing an arithmetic sign must produce different instructions.
