# Unsloth Triton RMS kernels

[Evidence](../../evidence/round72/results.json) · [Guard tests](../../tests/test_row_rms.py)

Use the [round 52](../round52/README.md) Qwen checkpoint, [round 41](../round41/README.md) comparison checkouts and round 71 runtime in .cache/round72/before/metalport. Retain the original wheel locally. The extractor verifies its SHA-256 before reading any source. It copies two whole decorated functions and supplies their Triton imports. No training code or package initialization runs here.

```sh
set -e
mkdir -p .cache/round72 outputs/round72 evidence/round72
curl -fLsS https://files.pythonhosted.org/packages/4d/32/02b391166614d236868d096c0a60e6236a15769dfd3ba7e22402117000cb/unsloth-2026.12.9-py3-none-any.whl -o .cache/round72/unsloth.whl
export PYTHONPATH=.:.cache/wan-mlx:.cache/t2v-env PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PYTHONPATH=.cache/round72/before python -B validation/round72/extract.py
for mode in source dynamic mpsify TorchDevice; do
    python -B validation/round72/measure.py "$mode"
done
for mode in source dynamic; do
    python -B validation/round72/generate.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round72/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round72/package/wheels
python -B -m zipfile -e .cache/round72/package/wheels/metalport-*.whl .cache/round72/unpacked
PYTHONPATH=.cache/round72/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round72/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round72/wheel-tests.log 2>&1
python -B validation/round72/score.py
```

The first route in each timing series is direct PyTorch MPS. The second uses the translated kernel. The generation harness temporarily substitutes each RMS forward in memory inside an isolated process. [Round 73](../round73/README.md) separately loads the actual package.
