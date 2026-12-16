# Unchanged interleaved rotary module and Qwen transfer

[Report](../../PERFORMANCE.md#rotary-layouts-in-cached-generation) · [Data](../../evidence/round101/results.json) · [Guard tests](../../tests/test_pair_rows.py)

Use the [Qwen setup](../round95/README.md), [competitors](../round20/README.md), and the previous runtime in .cache/round101/before/metalport. The scripts verify the actual source digest and the checkpoint digest. The first script imports the original standalone module directly from its own directory, including its host functions and launch code. This bypasses the rest of the package. The transfer harness temporarily replaces the rotary function in one test process and restores it afterwards.

```sh
set -e
mkdir -p outputs/round101 evidence/round101 .cache/round48/liger/src/liger_kernel/ops
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
curl -fsSL https://raw.githubusercontent.com/linkedin/Liger-Kernel/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/llama4_rope.py -o .cache/round48/liger/src/liger_kernel/ops/llama4_rope.py
PYTHONPATH=.cache/round101/before python -B validation/round101/measure.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round101/measure.py "$mode"; done
for mode in source dynamic; do python -B validation/round101/generate.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round101/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round101/package/wheels
python -B -m zipfile -e .cache/round101/package/wheels/metalport-*.whl .cache/round101/unpacked
PYTHONPATH=.cache/round101/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round101/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round101/wheel-tests.log 2>&1
python -B validation/round101/score.py
```

[Operator trials](measure.py) alternate direct MPS and translated calls, copying input data outside timing for both. Native results are fresh tensors, and translated results use caller-owned storage. The reference uses complex FP64 multiplication and conjugation. [Generation trials](generate.py) rotate the order of native, converted and direct half-split paths, time all layout conversions, and compare logits and all 24 key and value caches after eight IDs. Startup and first calls are separate.
