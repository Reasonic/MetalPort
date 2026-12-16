# HunyuanVideo packed projection samples

[Evidence](../../evidence/round84/results.json) · [Range checks](fetch.py) · [Negative and offset tests](../../tests/test_gguf_blocks.py)

Use [round 83](../round83/README.md) headers, the unchanged round 83 runtime under .cache/round84/before/metalport, Diffusers 0.35.2 and the pure Python gguf 0.19.0 from the [isolated environment](../round74/README.md). The range fetcher verifies the HTTP range, size and revision for each requested file. Use a local target for any supplemental Python packages.

```sh
set -e
mkdir -p .cache/round84/lib outputs/round84 evidence/round84
python -m pip install --target .cache/round84/lib --no-deps --only-binary=:all: gguf==0.19.0
python -B validation/round84/fetch.py
export PYTHONPATH=.:.cache/round84/lib:.cache/t2v-env PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round84/before:.cache/round84/lib:.cache/t2v-env python -B validation/round84/measure.py before
for mode in source dynamic; do python -B validation/round84/measure.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round84/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round84/package/wheels
python -B -m zipfile -e .cache/round84/package/wheels/metalport-*.whl .cache/round84/unpacked
PYTHONPATH=.cache/round84/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round84/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round84/wheel-tests.log 2>&1
python -B validation/round84/score.py
```

Each sample covers the first 64 output rows at width 2,048 of a block zero projection. The runner checks the actual Q, K and V offsets within one packed weight and the image MLP input. It compares ordinary Diffusers MPS unpacking with transformed calls using one initial and nine alternating warm samples. Both must match the original Diffusers CPU FP16 output exactly. The separate gguf NumPy decoder and original FP32 weights measure precision differences. Projection inputs are seeded random vectors. Only dequantization is timed.
