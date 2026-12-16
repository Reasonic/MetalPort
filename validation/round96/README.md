# Combining Triton flags and loop limits


[Results](../../evidence/round96/results.json) · [Guard tests](../../tests/test_counted_vector.py) · [Source fixtures](fixtures.py)

Use the saved [Wan](../round82/README.md) and [HunyuanVideo](../round89/README.md) latents, the [pinned competitors](../round20/README.md) and the saved round 95 runtime under .cache/round96/before/metalport. The input module defines two separate recurrences. One takes a single constexpr stop and the other uses a positive literal stride with an induction predicate. The first tests independent flags before and during the loop. The second selects the final update after the loop. Each launch selects one previously checked plan.

```sh
set -e
mkdir -p outputs/round96 evidence/round96
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round96/before python -B validation/round96/measure.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round96/measure.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round96/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round96/package/wheels
python -B -m zipfile -e .cache/round96/package/wheels/metalport-*.whl .cache/round96/unpacked
PYTHONPATH=.cache/round96/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round96/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round96/wheel-tests.log 2>&1
python -B validation/round96/score.py
```

Each case times direct PyTorch MPS and the translated Triton function in that order in the JSON. Call order alternates over one initial call and seven warm repetitions with MPS synchronization. Setup includes importing the transformed module. First timings can reuse a shader compiled for an earlier shape. NumPy checks every result. The two latents are flattened and converted to FP32 for testing. Guard regions and original inputs are checked separately. Neither video pipeline is changed. The local comparison packages stopped at Triton import.
