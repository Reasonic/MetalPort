# BF16 dot products in paged attention

[Report](../../PERFORMANCE.md#bf16-paged-attention-precision) · [Results](../../evidence/round115/results.json) · [Tests](../../tests/test_paged_precision.py)

Use the [round 114 environment](../round114/README.md). Save the previous runtime in .cache/round115/before/metalport before making changes. The scorer verifies the previous tree and compares the package with the current source.

```sh
set -e
mkdir -p outputs/round115 evidence/round115
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
for mode in source dynamic mpsify TorchDevice; do python -B validation/round115/measure.py "$mode"; done
for mode in source dynamic; do
  python -B validation/round115/compare.py "$mode"
  python -B validation/round115/generate.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round115/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round115/package/wheels
python -B -m zipfile -e .cache/round115/package/wheels/metalport-*.whl .cache/round115/unpacked
PYTHONPATH=.cache/round115/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round115/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round115/wheel-tests.log 2>&1
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round115/native.py "$mode"
  PYTHONPATH=.cache/round115/unpacked .cache/round74/env/bin/python -B validation/round115/native.py "wheel-$mode"
done
python -B validation/round115/score.py
```

[Decode comparison](compare.py) rotates three paths in order across ten trials. The first call is recorded separately. Native MPS receives contiguous dense inputs with grouped heads already expanded. Torch function overrides are disabled only for the native call. The other paths share a planned page table and alternate the verified previous shader with the new one. These paths additionally write a base-two log normalizer. The test covers 4, 32, 256, 1,024 and 4,096 keys in 16 query heads and four KV heads. Half the cases set the first component of each query and key to 4,096 to stress softmax centering. The CPU FP64 reference uses identical BF16 inputs. The [prefill check](measure.py) repeats the isolated and batched comparisons from round 114.

The [generation test](generate.py) reuses the [same probe](../round114/generate.py) with its original prompts and two additional pairs of lengths ten and nine. Each pair has four synchronized warm measurements per path. Separate replays compare native and paged attention on the native trajectory, and test an independent CPU FP64 attention control. These diagnostic CPU calculations are outside timed regions. Successful greedy checks do not imply exact logits or quality on other prompts.
