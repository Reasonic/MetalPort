# CUDA registration, scalar math and mixed-precision rows

[Measurements](../../evidence/round99/results.json) · [Results](../../PERFORMANCE.md#automatic-registration-and-fused-math) · [Negative tests](../../tests/test_source_math.py)

Use the round 98 snapshot at .cache/round99/before/metalport, the [CUDA example and isolated runtime](../round98/README.md), [latent files](../round97/README.md) and the pinned competitors. The scripts verify file digests before running.

```sh
set -e
mkdir -p outputs/round99 evidence/round99 .cache/round99 .cache/round48/liger/src/liger_kernel/ops
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
curl -fsSL https://raw.githubusercontent.com/pytorch/extension-cpp/9f8446e25710c83d85ec26fc55f3ebed2b937767/extension_cpp/extension_cpp/csrc/muladd.cpp -o .cache/round99/muladd.cpp
curl -fsSL https://raw.githubusercontent.com/linkedin/Liger-Kernel/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/geglu.py -o .cache/round48/liger/src/liger_kernel/ops/geglu.py
for task in measure paired unary capped; do
  PYTHONPATH=.cache/round99/before python -B validation/round99/$task.py before
  for mode in source dynamic; do python -B validation/round99/$task.py "$mode"; done
done
for task in measure unary; do
  for mode in mpsify TorchDevice; do python -B validation/round99/$task.py "$mode"; done
done
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round99/capped.py "isolated-$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round99/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round99/package/wheels
python -B -m zipfile -e .cache/round99/package/wheels/metalport-*.whl .cache/round99/unpacked
PYTHONPATH=.cache/round99/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round99/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round99/wheel-tests.log 2>&1
python -B validation/round99/score.py
```

The [Liger probe](measure.py) extracts both unchanged kernel definitions with a direct device math import. It bypasses package setup, compares explicit gradients and output against FP64 autograd and times a native MPS GELU pair. Each L2 pair lists native first. The [registration test](paired.py) imports a fixture using the standard PyTorch loader. It passes both original sources, checks the three outputs and rejects schema mutations. The [unary probe](unary.py) uses two saved model buffers and synthetic tails. The [bias probe](capped.py) uses a dense FP64 reference and an expanded-head MPS control. Each records a separate first call and alternating synchronized warm trials.
