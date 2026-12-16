# Timing pairs on the default queue

[Evidence](../../evidence/round94/results.json) · [Failure tests](../../tests/test_events.py) · [Test caller](backend.py)

Use the [round 74](../round74/README.md) separate environment and the round 93 runtime at .cache/round94/before/metalport. The watchdog sets a 25-second deadline for each process. Run with an idle M5.

```sh
set -e
mkdir -p outputs/round94 evidence/round94
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0
PYTHONPATH=.cache/round94/before python -B validation/round94/watch.py before
for mode in source dynamic; do
    python -B validation/round94/watch.py "$mode"
    .cache/round74/env/bin/python -B validation/round94/watch.py "isolated-$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round94/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round94/package/wheels
python -B -m zipfile -e .cache/round94/package/wheels/metalport-*.whl .cache/round94/unpacked
PYTHONPATH=.cache/round94/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round94/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round94/wheel-tests.log 2>&1
python -B validation/round94/score.py
```

A translated timing pair is reused across all 24 iterations per process. The native control uses a fresh pair each time. Only the translated path repeats the elapsed time query. Each process also drops a temporary MPS buffer after a nonblocking round trip, verifies its storage is retained, synchronizes an untimed event and checks both release and exact host output. The separate 2.14 environment uses verified pinned CPU buffers. Both tests use the single default queue.
