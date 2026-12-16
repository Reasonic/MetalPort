# Bounded loops and rectangular tensor wrappers

[Evidence](../../evidence/round71/results.json) · [Guard tests](../../tests/test_compiler.py) · [Fixtures](fixtures.py)

Use the [round 70](../round70/README.md) Wan latent and its SHA-256 record, that round's runtime saved to .cache/round71/before/metalport, pycparser, pinned comparison checkouts and the existing suite dependencies. Run the video commands separately from other GPU work.

```sh
set -e
mkdir -p .cache/round71/src outputs/round71 evidence/round71
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PYTHONPATH=.cache/round71/before python -B validation/round71/before.py
for mode in source dynamic mpsify TorchDevice; do
    python -B validation/round71/measure.py "$mode"
done
PYTHONPATH=.:.cache/round70/lib:.cache/t2v-env python -B validation/round70/video.py dynamic 384x640x17x40 5-3.5
PYTHONPATH=.:.cache/round70/lib:.cache/t2v-env python -B validation/round70/decode.py 384x640x17x40-5-3.5-dynamic mps
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round71/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round71/package/wheels
python -B -m zipfile -e .cache/round71/package/wheels/metalport-*.whl .cache/round71/unpacked
PYTHONPATH=.cache/round71/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round71/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round71/wheel-tests.log 2>&1
python -B validation/round71/score.py
```

Loop samples list direct MPS, generated Metal and staged tensor evaluation of the same plan. Wrapper samples list direct MPS and generated Metal. Each first-call timing precedes nine synchronized warm samples in rotating order. The original dynamic load_inline caller retains its review warnings. Every declaration, binding, allocation and launch must pass the runtime check. No native extensions are built. The competitor checks stop at the same Triton import before the wrapper runs.

The 230,400-element transfer uses the saved Wan latent. The polynomial input is clamped and the refinement input is scaled into its domain. These are component checks separate from the video generation experiment.
