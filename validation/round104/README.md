# Batched FlashInfer page decoding

[Report](../../PERFORMANCE.md#batched-decode-from-page-tables) · [Evidence](../../evidence/round104/results.json) · [Guard tests](../../tests/test_infer_paged.py)

Use the round 103 runtime at .cache/round104/before/metalport, the [Qwen checkpoint](../round95/README.md) and [pinned competitors](../round20/README.md). The wrapper follows the [upstream decoder source](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/decode.py) inspected with SHA-256 c3cc53403d4e6fca9dfd041ccd04eb99a0fa150a48b064fbbaa329aeef3eb32d. No FlashInfer binaries are required. Use the [isolated 2.14 build](../round98/README.md) for the separate queue and allocator rerun.

```sh
set -e
mkdir -p outputs/round104 evidence/round104
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round104/before python -B validation/round104/measure.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round104/measure.py "$mode"; done
for mode in source dynamic; do python -B validation/round104/generate.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round104/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round104/package/wheels
python -B -m zipfile -e .cache/round104/package/wheels/metalport-*.whl .cache/round104/unpacked
PYTHONPATH=.cache/round104/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round104/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round104/wheel-tests.log 2>&1
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round104/native.py "$mode"
  PYTHONPATH=.cache/round104/unpacked .cache/round74/env/bin/python -B validation/round104/native.py "wheel-$mode"
done
python -B validation/round104/score.py
```

The [probe](measure.py) uses shared prefixes, non-monotone page IDs, poisoned padding and partial tails. It changes the original page index array after plan creation and checks the original mapping. Both layouts are compared with FP64 CPU and FP32 MPS controls using direct logical token indices. Caller-owned packed outputs include sentinel borders. The separate-page path allocates results. The native reference collects dense requests and loops over them.

The [Qwen transfer](generate.py) compares normal SDPA and a temporary in-process decode hook on identical model weights. Prefill uses the native implementation. Each decode step creates a plan shared by all 24 layers, reverses the order of four-token pages, pads dead slots with NaNs and includes the repacking cost in the timed path. The hook is restored after every trial. This comparison does not require changes to the installed Transformers package.
