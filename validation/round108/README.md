# Guarded local assignments in CUDA kernels

[Scope](../../COMPATIBILITY.md#guarded-local-assignments) · [Host results](../../evidence/round108/host.json) · [Tests](../../tests/test_cuda_updates.py)

Use Python 3.13 with pycparser, PyTorch 2.9.1, torchvision 0.24.1, clang++, the [Wan](../round82/README.md) and [HunyuanVideo](../round89/README.md) operator inputs and the same .cache/ports/sailboat.png used in [round 106](../round106/README.md). Extract the v0.16 runtime under .cache/round108/before/metalport. The classifier uses the [public torchvision weights](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth). The scripts verify the downloaded file and image before loading them.

## CPU differential checks

Use a CPU-only session with MPS unavailable for this subset. Keep the wheel output directory empty before building.

```sh
set -e
mkdir -p outputs/round108 evidence/round108 .cache/round108/package/wheels
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
curl -fsSL https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth -o .cache/round108/mobilenet_v3_small-047dcff4.pth
PYTHONPATH=.cache/round108/before python -B validation/round108/measure.py before
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round108/package/wheels
python -B -m zipfile -e .cache/round108/package/wheels/metalport-*.whl .cache/round108/unpacked
PYTHONPATH=. python -B -P -m unittest discover -s tests -p 'test_cuda*.py' -v >outputs/round108/parser-source.log 2>&1
PYTHONPATH=.cache/round108/unpacked:. python -B -P -m unittest discover -s tests -p 'test_cuda*.py' -v >outputs/round108/parser-wheel.log 2>&1
python -B validation/round108/host.py
```

The [host check](host.py) compiles only the two fixed [fixtures](fixtures.py) and the corresponding generated scalar bodies as C++ with contraction disabled. It compares every active output and 128 sentinel positions per buffer. Both use a host loop over simulated indices. There is no GPU execution or dynamic CPU fallback. The model check temporarily replaces hard sigmoid and hard swish in one pretrained classifier, including the in-place updates.

## M5 validation

Use the [pinned competitors](../round20/README.md) and [isolated native build](../round98/README.md). The [validated probes](../../evidence/round108/results.json) time native MPS, generated inline extension and RawKernel after synchronization. Model and operator measurements separate setup, first call and warm samples. Run only when the GPU is free. Reuse the extracted wheel above.

```sh
for mode in source dynamic mpsify TorchDevice; do python -B validation/round108/measure.py "$mode"; done
for mode in source dynamic; do python -B validation/round108/classify.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round108/tests.log 2>&1
PYTHONPATH=.cache/round108/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round108/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round108/wheel-tests.log 2>&1
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round108/native.py "$mode"
  PYTHONPATH=.cache/round108/unpacked .cache/round74/env/bin/python -B validation/round108/native.py "wheel-$mode"
done
python -B validation/round108/score.py
```
