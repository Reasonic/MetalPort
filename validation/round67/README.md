# Default queue contexts and lifetime checks

[Results](../../evidence/round67/results.json) · [Performance](../../PERFORMANCE.md#default-queue-lifetimes) · [Boundary tests](../../tests/test_events.py)

Use the saved round 66 runtime at .cache/round67/before/metalport, the [round 60 Diffusers package](../round60/README.md), the [round 46 FastWan and Qwen checkpoints](../round46/README.md) and [comparison checkouts](../round20/README.md).

```sh
set -e
mkdir -p .cache/round67 outputs/round67 evidence/round67
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round67/before python -B validation/round67/measure.py before
for mode in source dynamic; do
    python -B validation/round67/measure.py "$mode"
    python -B validation/round67/transfer.py "$mode"
done
for mode in mpsify TorchDevice; do
    python -B validation/round67/compare.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round67/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round67/package/wheels
python -B -m zipfile -e .cache/round67/package/wheels/metalport-*.whl .cache/round67/unpacked
PYTHONPATH=.cache/round67/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round67/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round67/wheel-tests.log 2>&1
python -B validation/round67/score.py
```

The [caller](measure.py) uses one current queue and one default queue reference. Both denote the only available MPS queue. The query results depend on scheduling. Only completion after synchronization is required. The [transfer check](transfer.py) extracts one unchanged method from Diffusers and uses MPS destination placeholders. It does not run the group offloader, create another stream or enable pinning. Timing arrays give direct MPS then the adapted caller. First calls and warm samples are separate. The [comparison](compare.py) checks execution of the queue caller with the same inputs.
