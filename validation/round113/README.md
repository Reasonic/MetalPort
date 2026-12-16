# KernelBench GELU and SigLIP transfer

[Results](../../evidence/round113/results.json) · [Report](../../PERFORMANCE.md#kernelbench-gelu-and-siglip) · [Guard tests](../../tests/test_cuda_pair.py)

The [pinned KernelBench GELU module](https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/src/kernelbench/prompts/few_shot/model_new_ex_fuse_gelu.py) was a negative test in [round 112](../round112/README.md). Both source files remain unchanged in the previous scratch folder. Keep the pre-change runtime at .cache/round113/before/metalport. Use pycparser, torch 2.9.1, Transformers 4.57.3, the SigLIP snapshot identified in [ports.lock.json](../../ports.lock.json) at .cache/ports/siglip and the sailboat.png and cats.png inputs under .cache/ports. The [competitor checkouts](../round20/README.md) and [separate PyTorch 2.14 build](../round98/README.md) follow the existing validation setup.

```sh
mkdir -p .cache/round112/upstream
for name in model_new_ex_add model_new_ex_fuse_gelu; do
  curl -fsSL "https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/src/kernelbench/prompts/few_shot/$name.py" -o ".cache/round112/upstream/$name.py"
done

set -e
mkdir -p outputs/round113 evidence/round113
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round113/before python -B validation/round113/measure.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round113/measure.py "$mode"; done
for mode in source dynamic; do python -B validation/round113/siglip.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round113/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round113/package/wheels
python -B -m zipfile -e .cache/round113/package/wheels/metalport-*.whl .cache/round113/unpacked
PYTHONPATH=.cache/round113/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round113/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round113/wheel-tests.log 2>&1
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round113/native.py "$mode"
  PYTHONPATH=.cache/round113/unpacked .cache/round74/env/bin/python -B validation/round113/native.py "wheel-$mode"
done
python -B validation/round113/score.py
```

The [operator probe](measure.py) rotates native MPS tanh-approximate GELU, the original model wrapper and the caller-owned output function. The output buffer has a nonzero offset and sentinel borders. The probe verifies output identity, input preservation and eight invalid launches. Every trial synchronizes at both boundaries. Setup and first calls are recorded separately.

The [SigLIP transfer](siglip.py) evaluates both pretrained towers on two images and three texts. A temporary hook replaces the existing tanh GELU calls, once per variant. All paths use inference mode and the original method is restored after each trial. Each iteration checks the complete ranking and compares the similarity logits, image embeddings and text embeddings against native MPS.
