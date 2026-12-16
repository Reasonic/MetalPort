# A held-out inline CUDA extension

[Results](../../evidence/round105/results.json) · [Report](../../PERFORMANCE.md#gpu-mode-matrix-extension-and-qwen-transfer) · [Guard tests](../../tests/test_inline_extents.py)

The [pinned GPU MODE example](https://github.com/gpu-mode/profiling-cuda-in-torch/blob/333ba64033f6fdcbd690bf47f3529f833e45e0c1/load_inline.py) is imported unchanged. Use pycparser, the [Qwen2.5 checkpoint](../round95/README.md), [competitor checkouts](../round20/README.md), [isolated native build](../round98/README.md) and the pre-change runtime at .cache/round105/before/metalport. Keep implicit MPS fallback disabled. The pinned upstream code runs at import time.

```sh
mkdir -p .cache/round105/upstream
curl -fsSL https://raw.githubusercontent.com/gpu-mode/profiling-cuda-in-torch/333ba64033f6fdcbd690bf47f3529f833e45e0c1/load_inline.py -o .cache/round105/upstream/load_inline.py

set -e
mkdir -p outputs/round105 evidence/round105
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round105/before python -B validation/round105/measure.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round105/measure.py "$mode"; done
for mode in source dynamic; do python -B validation/round105/generate.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round105/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round105/package/wheels
python -B -m zipfile -e .cache/round105/package/wheels/metalport-*.whl .cache/round105/unpacked
PYTHONPATH=.cache/round105/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round105/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round105/wheel-tests.log 2>&1
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round105/native.py "$mode"
  PYTHONPATH=.cache/round105/unpacked .cache/round74/env/bin/python -B validation/round105/native.py "wheel-$mode"
done
python -B validation/round105/score.py
```

The [operator test](measure.py) checks the upstream SHA-256, demonstration output and untouched offset inputs. For each matrix, it rotates native torch.square, the generated extension and native torch.mul in that order. All three paths synchronize before and after each call. Raw times are milliseconds with the first call separate. Setup includes importing and executing the demonstration. Six unsupported inputs per mode cover rank, layout, dtype, host tensors and an empty extent. Competitors are imported before Torch in independent processes with scratch build directories.

The [model test](generate.py) is a separate transfer experiment. It temporarily replaces the RMSNorm forward method in memory for alternating trials on unchanged weights. It restores the method and compares tokens, logits and all 24 layers of cached keys and values. Setup records model loading separately in seconds. Each placement ran 1,960 translated squares in five eight-token trials, plus one upstream demonstration. The [scorer](score.py) checks the original runtime, current wheel, both regression logs and the separate native probes. General CUDA compilation remains open. The transfer reuses an existing model family.
