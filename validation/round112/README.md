# KernelBench inline addition

[Results](../../evidence/round112/results.json) · [Report](../../PERFORMANCE.md#kernelbench-addition-and-qwen-residuals) · [Guard tests](../../tests/test_generated_binding.py)

The [KernelBench elementwise caller](https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/src/kernelbench/prompts/few_shot/model_new_ex_add.py) is imported unchanged. A second [GELU caller](https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/src/kernelbench/prompts/few_shot/model_new_ex_fuse_gelu.py) checks that the loader still rejects a multi-export wrapper. Use pycparser, the [Qwen2.5 checkpoint](../round95/README.md), [competitor checkouts](../round20/README.md), [isolated native build](../round98/README.md) and the pre-change runtime at .cache/round112/before/metalport. Keep implicit MPS fallback disabled. Each upstream module requests compilation at import time.

```sh
mkdir -p .cache/round112/upstream
for name in model_new_ex_add model_new_ex_fuse_gelu; do
  curl -fsSL "https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/src/kernelbench/prompts/few_shot/$name.py" -o ".cache/round112/upstream/$name.py"
done

set -e
mkdir -p outputs/round112 evidence/round112
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round112/before python -B validation/round112/measure.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round112/measure.py "$mode"; done
for mode in source dynamic; do python -B validation/round112/generate.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round112/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round112/package/wheels
python -B -m zipfile -e .cache/round112/package/wheels/metalport-*.whl .cache/round112/unpacked
PYTHONPATH=.cache/round112/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round112/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round112/wheel-tests.log 2>&1
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round112/native.py "$mode"
  PYTHONPATH=.cache/round112/unpacked .cache/round74/env/bin/python -B validation/round112/native.py "wheel-$mode"
done
for mode in source dynamic; do
  PYTHONPATH=.cache/round108/before python -B validation/round112/recheck.py 107 "$mode"
  PYTHONPATH=.cache/round112/before python -B validation/round112/recheck.py 111 "$mode"
done
python -B validation/round112/score.py
```

The [operator test](measure.py) verifies both upstream hashes. It alternates native addition and the imported model on five offset input shapes. Each call synchronizes separately. The first invocation and import are excluded from the warm median. Six invalid pairs cover mismatched shape, layout, dtype, device and empty input. Each competitor is imported before Torch and has a private scratch build directory.

The [Qwen probe](generate.py) temporarily redirects equal-shape FP32 hidden-state additions to the imported operator. It verifies 48 calls per generation step and restores the original method. This tests transfer to a pretrained checkpoint, independently of support for KernelBench as a collection.

The [earlier attention controls](recheck.py) use the original round 107 and 111 runtime snapshots at .cache/round108/before and .cache/round112/before respectively. Each probe now asserts inference mode with gradients disabled on both paths. The new evidence supersedes the earlier generation timings only. Neither additional upstream files nor weights are bundled.
