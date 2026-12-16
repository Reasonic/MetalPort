# Custom masks on shared KV pages

[Report](../../PERFORMANCE.md#masked-prefill-from-page-tables) · [Evidence](../../evidence/round111/results.json) · [Guard tests](../../tests/test_paged_mask.py)

Use the round 110 runtime at .cache/round111/before/metalport, the [Qwen checkpoint](../round95/README.md) and [pinned competitors](../round20/README.md). The wrapper follows the [upstream prefill source](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/prefill.py) inspected with SHA-256 9ad9a2c1a5cd3b5062040f497d282afd4ee0f4adcd5732fe07a80fe9c373b392. No FlashInfer binaries are required. Use the [isolated 2.14 build](../round98/README.md) for the separate queue and allocator rerun.

```sh
set -e
mkdir -p outputs/round111 evidence/round111
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round111/before python -B validation/round111/measure.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round111/measure.py "$mode"; done
for mode in source dynamic; do python -B validation/round111/generate.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round111/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round111/package/wheels
python -B -m zipfile -e .cache/round111/package/wheels/metalport-*.whl .cache/round111/unpacked
PYTHONPATH=.cache/round111/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round111/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round111/wheel-tests.log 2>&1
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round111/native.py "$mode"
  PYTHONPATH=.cache/round111/unpacked .cache/round74/env/bin/python -B validation/round111/native.py "wheel-$mode"
done
python -B validation/round111/score.py
```

The [probe](measure.py) uses the [same caller](../round107/callers/prefill107.py) for both placements. The previous runtime recognized the import but rejected both custom mask plans. For the new plans it checks a dense FP64 CPU reconstruction and a dense FP32 MPS control. Requests share leading pages, then diverge in their page lists. Every multi-query request has one fully hidden row. The masks allow the last key even on some earlier queries, exercising replacement of the causal mask. Boolean batches use concatenated matrices. Single requests use independent little-endian NumPy packing across query boundaries.

The [Qwen probe](generate.py) temporarily substitutes attention in all 24 layers. It generates a causal mask explicitly instead of relying on the causal flag. The prompt mask is packed on MPS. Each cached step takes a boolean vector. Generation times include mask creation, planning and repacking dense caches into reversed physical pages, with model loading and first calls reported separately.

The [matched inference rerun](../../PERFORMANCE.md#matched-qwen-inference-controls) supersedes the original Qwen timings. The generation script now checks that gradients are disabled on both paths. See [round 112](../round112/README.md) for the pinned runtime comparison.
