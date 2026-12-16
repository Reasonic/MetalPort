# Tiled Triton loops over rows

[Host evidence](../../evidence/round109/cpu.json) · [Tests](../../tests/test_row_loop.py) · [Scope](../../COMPATIBILITY.md#tiled-row-loops)

The [probe](measure.py) extracts the unchanged `_kldiv_kernel_backward` definition from the [pinned Liger file](https://github.com/linkedin/Liger-Kernel/blob/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/kl_div.py). Place that file under .cache/round48/liger/src/liger_kernel/ops. Only the two Triton imports are added. The script checks the file hash before extraction. Use the [previous runtime](../../evidence/round108/host.json) under .cache/round109/before/metalport, the [MobileNetV3 inputs](../round108/README.md) and Python 3.13 with torch 2.9.1 and torchvision 0.24.1.

## CPU checks

Use a CPU session with MPS unavailable. Each placement runs in a fresh process. The CPU subset uses unittest discovery on test files matching `test_*row*.py`, `test_*vector*.py` or `test_terminal_returns.py`.

```sh
set -e
mkdir -p outputs/round109 evidence/round109
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round109/before python -B validation/round109/measure.py before
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round109/package/wheels
python -B -m zipfile -e .cache/round109/package/wheels/metalport-*.whl .cache/round109/unpacked
for mode in cpu-source cpu-dynamic; do
  python -B validation/round109/measure.py "$mode"
  python -B validation/round109/classify.py "$mode"
done
for t in source wheel; do
  base=.
  if [ "$t" = wheel ]; then base=.cache/round109/unpacked; fi
  PYTHONPATH=$base:. python -B -P -c '
import pathlib, metalport, unittest, sys
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(sys.argv[1]+"/metalport").resolve()
suite=unittest.TestSuite(unittest.defaultTestLoader.discover("tests",pattern=p) for p in ["test_*row*.py","test_*vector*.py","test_terminal_returns.py"])
raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
' "$base" >outputs/round109/subset-$t.log 2>&1
done
python -B validation/round109/score.py cpu
```

## M5 validation

Run the M5 validation from [round 108](../round108/README.md) against its preserved source and wheel first. For the [M5 checks](../../evidence/round109/results.json) use the round 109 source and wheel, [competitors](../round20/README.md) and [isolated PyTorch 2.14 environment](../round98/README.md). The [classifier transfer](classify.py) measures the input derivative of summed KL divergence on log probabilities and probabilities from a frozen classifier. It checks an operator against independent CPU autograd after inference. It does not train the model.

```sh
for mode in source dynamic mpsify TorchDevice; do python -B validation/round109/measure.py "$mode"; done
for mode in source dynamic; do python -B validation/round109/classify.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round109/tests.log 2>&1
PYTHONPATH=.cache/round109/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round109/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round109/wheel-tests.log 2>&1
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round109/native.py "$mode"
  PYTHONPATH=.cache/round109/unpacked .cache/round74/env/bin/python -B validation/round109/native.py "wheel-$mode"
done
python -B validation/round109/score.py mps
```
