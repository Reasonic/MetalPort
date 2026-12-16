# HunyuanVideo 1.5 double block 0

[Results](../../evidence/round87/results.json) · [Parameter checks](mapping.py) · [Controls](control.py)

Use the pinned [headers](../round83/README.md), [gguf 0.19 environment](../round84/README.md), [Diffusers 0.37.1](../round60/README.md), [comparison packages](../round20/README.md) and the round 86 runtime under .cache/round87/before/metalport. The loader checks an 88,204,288-byte packed range and reference samples from every target tensor in block zero. The independent mapping check uses [upstream conversion rules](https://github.com/huggingface/diffusers/blob/0219aeedad73d07c381652975579b327836fc77f/scripts/convert_hunyuan_video1_5_to_diffusers.py) plus equal QKV splits, and checks held-out values including the final scale and shift order.

```sh
set -e
mkdir -p .cache/round84/lib outputs/round87 evidence/round87
mkdir -p .cache/round87
python -B validation/round87/weights.py
python -B validation/round87/mapping.py
export PYTHONPATH=.:.cache/round60/lib:.cache/round84/lib:.cache/t2v-env PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round87/before:.cache/round60/lib:.cache/round84/lib:.cache/t2v-env python -B validation/round87/measure.py before
for mode in source dynamic; do python -B validation/round87/measure.py "$mode"; done
for mode in native mpsify TorchDevice; do python -B validation/round87/control.py "$mode"; done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round87/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round87/package/wheels
python -B -m zipfile -e .cache/round87/package/wheels/metalport-*.whl .cache/round87/unpacked
PYTHONPATH=.cache/round87/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round87/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round87/wheel-tests.log 2>&1
python -B validation/round87/score.py
```

Each MetalPort run checks the whole dequantized block against CPU and stock MPS and alternates the paired timings. Quantized weights are unpacked into FP16 before calling the original Diffusers block. The CPU FP32 forward uses the same unpacked weights cast to FP32. Synthetic video and text states include a two-token padding mask and three-dimensional rotary embeddings. All timing samples are synchronized. Each matrix has five warm trials and each block has seven, with first calls recorded separately. The comparison table uses separate processes, with fixtures built before activating the competitor because TorchDevice redirected the CPU random generator. This checks masked joint attention and modulation in one block. Generation quality is untested.
