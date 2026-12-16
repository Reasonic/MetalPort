# Segmented mask packing and BF16 attention

[Measurements](../../PERFORMANCE.md#segmented-masks-and-bf16-generation) · [Results](../../evidence/round114/results.json) · [Guard tests](../../tests/test_segment_pack.py)

Use the [round 111 environment](../round111/README.md), with the previous runtime under .cache/round114/before/metalport. The interface hashes in the results identify the inspected [FlashInfer packing source](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/quantization/packbits.py) and [paged prefill source](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/prefill.py). No CUDA extension is installed. The [caller](callers/pre114.py) imports both public paths.

```sh
set -e
mkdir -p outputs/round114 evidence/round114
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
PYTHONPATH=.cache/round114/before python -B validation/round114/measure.py before
for mode in source dynamic mpsify TorchDevice; do python -B validation/round114/measure.py "$mode"; done
for mode in source dynamic; do
  python -B validation/round114/generate.py "$mode"
  python -B validation/round114/generate.py "$mode" diagnose
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round114/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round114/package/wheels
python -B -m zipfile -e .cache/round114/package/wheels/metalport-*.whl .cache/round114/unpacked
PYTHONPATH=.cache/round114/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round114/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round114/wheel-tests.log 2>&1
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round114/native.py "$mode"
  PYTHONPATH=.cache/round114/unpacked .cache/round74/env/bin/python -B validation/round114/native.py "wheel-$mode"
done
python -B validation/round114/score.py
```

The [operator test](measure.py) checks 20 combinations per mode with two to four requests, shared pages, empty mask rows, variable lengths and caller mutation after planning. Byte offsets and payloads must match independently packed NumPy segments. Timed packing compares a per-request MPS loop with one Metal dispatch including metadata validation. The same five packing samples are associated with all four cache variants of a shape. Count each shape once. Paged results and base-two log normalizers must match the individual boolean-mask calls bit for bit. A CPU FP64 calculation checks accuracy separately.

The [model probe](generate.py) compares native SDPA, paged boolean masks and paged segmented masks with the same BF16 Qwen weights. A temporary Transformers hook handles cache repacking for the paged variants. Each trial covers eight greedy steps for two prompts. An extra untimed replay feeds the native tokens to the segmented path. The diagnostic run keeps native results in the forward pass and compares both attention operators with explicit CPU FP64 arithmetic on identical inputs. A separate greedy run uses CPU FP64 SDPA at each layer with results cast back to BF16. All CPU reference work is explicit and excluded from performance timings.

The [scorer](score.py) verifies the recorded failure as well as the passing checks. A successful score means that the evidence is internally consistent. BF16 greedy equivalence against native SDPA remains open.
