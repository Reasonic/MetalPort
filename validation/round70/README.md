# Pitched buffers and independently encoded Wan features

Use the [round 51 checkpoint and environment](../round51/README.md), [round 69](../round69/README.md) runtime saved under .cache/round70/before/metalport and the pinned competitor checkouts. Install the optional text-cleaning dependency directly into the workspace. The stored MPS embeddings are used only for comparison. The independent CPU pass uses the checkpoint and original Transformers stack, temporarily expanding one block to FP32 and releasing it after use. It runs on both prompts at the full padded length.

```sh
set -e
mkdir -p outputs/round70 evidence/round70 .cache/round70
python -m pip install --only-binary=:all: --no-deps --target .cache/round70/lib ftfy==6.3.1
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PYTHONPATH=.cache/round70/before python -B validation/round70/measure.py before
PYTHONPATH=.:.cache/round70/lib:.cache/t2v-env python -B validation/round70/encode.py
for mode in source dynamic mpsify TorchDevice; do
    python -B validation/round70/measure.py "$mode"
done
PYTHONPATH=.:.cache/round70/lib:.cache/t2v-env python -B validation/round70/video.py source 384x640x17x20 5-5
PYTHONPATH=.:.cache/round70/lib:.cache/t2v-env python -B validation/round70/decode.py 384x640x17x20-5-5-source mps
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round70/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round70/package/wheels
python -B -m zipfile -e .cache/round70/package/wheels/metalport-*.whl .cache/round70/unpacked
PYTHONPATH=.cache/round70/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round70/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round70/wheel-tests.log 2>&1
python -B validation/round70/score.py
```

The [benchmarks](measure.py) use three kernels, five shapes, two offsets and two placements. The first and last results include all padding and outer guards. Native and translated launches alternate in order. First-call timing is separate from nine warm samples. [Additional tests](../../tests/test_cuda_pitch.py) check bitwise preservation of NaN padding and invalid launches before any writes.

Use separate denoising and decoding processes for the larger Wan input. The scripts limit the MPS allocator for these processes. Driver allocation samples at step boundaries do not measure peak process memory. The score attaches visual review only for the recorded output digest. [Results](../../evidence/round70/results.json)
