# Launch-selected Triton loop stops

[Results](../../evidence/round91/results.json) · [Guard tests](../../tests/test_counted_vector.py) · [Source fixtures](fixtures.py)

Use the saved [Wan](../round82/README.md) and [HunyuanVideo](../round89/README.md) latents, the [pinned competitors](../round20/README.md) and the saved round 90 runtime under .cache/round91/before/metalport. The input module defines two separate recurrences. One takes a single constexpr stop and the other uses a positive literal stride with an induction predicate. Each launch selects one previously checked plan.

```sh
set -e
mkdir -p outputs/round91 evidence/round91
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round91/before python -B validation/round91/measure.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round91/measure.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round91/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round91/package/wheels
python -B -m zipfile -e .cache/round91/package/wheels/metalport-*.whl .cache/round91/unpacked
PYTHONPATH=.cache/round91/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round91/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round91/wheel-tests.log 2>&1
python -B validation/round91/score.py
```

Each case times direct PyTorch MPS and the translated Triton function in that order in the JSON. Call order alternates over one initial call and seven warm repetitions with MPS synchronization. Setup includes importing the transformed module. First timings can reuse a shader compiled for an earlier shape. NumPy checks every result. The two latents are flattened and converted to FP32 for testing. Guard regions and original inputs are checked separately. Neither video pipeline is changed. The local comparison packages stopped at Triton import.
