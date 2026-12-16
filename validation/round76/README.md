# Timing pairs on the default queue

[Evidence](../../evidence/round76/results.json) · [Failure tests](../../tests/test_events.py) · [Original caller](../round38/backend.py)

Use the [round 74](../round74/README.md) separate environment and the round 75 runtime at .cache/round76/before/metalport. The watchdog sets a 25-second deadline for each process. Run with an idle M5.

```sh
set -e
mkdir -p outputs/round76 evidence/round76
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0
PYTHONPATH=.cache/round76/before python -B validation/round76/watch.py before
for mode in source dynamic; do
    python -B validation/round76/watch.py "$mode"
    .cache/round74/env/bin/python -B validation/round76/watch.py "isolated-$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round76/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round76/package/wheels
python -B -m zipfile -e .cache/round76/package/wheels/metalport-*.whl .cache/round76/unpacked
PYTHONPATH=.cache/round76/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round76/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round76/wheel-tests.log 2>&1
python -B validation/round76/score.py
```

Each pair lists native MPS followed by the translated caller. Each entry lists the event duration and synchronized wall time in milliseconds. The runner alternates order. Only the translated end marker is read repeatedly. The [round 75 watchdog](../round75/watch.py) tests the raw native failure separately.
