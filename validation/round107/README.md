# Batched FlashInfer paged prefill

[Report](../../PERFORMANCE.md#prefill-from-page-tables) · [Evidence](../../evidence/round107/results.json) · [Guard tests](../../tests/test_infer_paged.py)

Use the round 106 runtime at .cache/round107/before/metalport, the [Qwen checkpoint](../round95/README.md) and [pinned competitors](../round20/README.md). The wrapper follows the [upstream prefill source](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/prefill.py) inspected with SHA-256 9ad9a2c1a5cd3b5062040f497d282afd4ee0f4adcd5732fe07a80fe9c373b392. No FlashInfer binaries are required. Use the [isolated 2.14 build](../round98/README.md) for the separate queue and allocator rerun.

```sh
set -e
mkdir -p outputs/round107 evidence/round107
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round107/before python -B validation/round107/measure.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round107/measure.py "$mode"; done
for mode in source dynamic; do python -B validation/round107/generate.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round107/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round107/package/wheels
python -B -m zipfile -e .cache/round107/package/wheels/metalport-*.whl .cache/round107/unpacked
PYTHONPATH=.cache/round107/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round107/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round107/wheel-tests.log 2>&1
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round107/native.py "$mode"
  PYTHONPATH=.cache/round107/unpacked .cache/round74/env/bin/python -B validation/round107/native.py "wheel-$mode"
done
python -B validation/round107/score.py
```

The [probe](measure.py) uses shared prefixes, non-monotone page IDs, poisoned padding and partial tails. It changes all original query and page metadata after plan creation and checks the original mapping. Both layouts are compared with FP64 CPU and FP32 MPS controls using direct logical token indices. Caller-owned packed outputs include sentinel borders. The separate-page path allocates results. The native reference collects dense requests and loops over them.

The [Qwen transfer](generate.py) compares normal SDPA and a temporary attention hook on identical model weights. Each prefill or decode step creates a plan shared by all 24 layers, reverses the order of four-token pages, pads dead slots with NaNs and includes the repacking cost in the timed path. The hook is restored after every trial. This comparison does not require changes to the installed Transformers package.

The [matched inference rerun](../../PERFORMANCE.md#matched-qwen-inference-controls) supersedes the original Qwen timings. The generation script now checks that gradients are disabled on both paths. See [round 112](../round112/README.md) for the pinned runtime comparison.
