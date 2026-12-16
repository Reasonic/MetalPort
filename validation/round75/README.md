# Partitioned vLLM attention and native diagnostics

[Evidence](../../evidence/round75/results.json) · [Tests](../../tests/test_partition.py)

Use the pinned [round 66](../round66/README.md) vLLM files and Qwen weights, the round 74 runtime at .cache/round75/before/metalport and its isolated environment. The upstream wrapper is copied intact. The test harness substitutes one final attention layer for cached token decode. It does not run the whole vLLM engine.

```sh
set -e
mkdir -p outputs/round75 evidence/round75
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round75/before python -B validation/round75/before.py before
for mode in mpsify TorchDevice; do python -B validation/round75/before.py "$mode"; done
for mode in source dynamic staged-source staged-dynamic; do python -B validation/round75/measure.py "$mode"; done
for mode in source dynamic; do python -B validation/round75/generate.py "$mode"; done
python -B validation/round75/watch.py
export PYTHONPATH=.:.cache/round70/lib:.cache/t2v-env
python -B validation/round70/video.py native 384x640x17x20 5-1 5-2
python -B validation/round75/preview.py
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round75/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round75/package/wheels
python -B -m zipfile -e .cache/round75/package/wheels/metalport-*.whl .cache/round75/unpacked
PYTHONPATH=.cache/round75/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round75/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round75/wheel-tests.log 2>&1
python -B validation/round75/score.py
```

The raw event probe can hang. Only invoke it through the watchdog. Each interpreter gets a separate twelve-second limit. The preview uses the previously saved guidance 5 latent and two new native runs. Only the initial causal frame was decoded. Compare the images manually against [review notes](review.json). Retain the original images and digests for historical scoring.

The scorer also checks three historical intermediate series. Initial generation always launched a merge, single generation skipped that merge for one partition and split measurements read lengths and tables separately. The current source reproduces the final measurements. Historical reruns require the corresponding intermediate trees or preserved historical JSON files.

The dense comparison has ready-to-use expanded keys and values. Staged attention includes cache lookup, scratch writes and reduction. All times use explicit synchronization with first calls separate. Competitors were checked for operator availability.
