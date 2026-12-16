# Parallel reduction in paged decode

[Measurements](../../PERFORMANCE.md#parallel-paged-decode) · [Samples](../../evidence/round116/results.json) · [Tests](../../tests/test_split_decode.py)

Use the [round 115 environment](../round115/README.md). Save the previous runtime in .cache/round116/before/metalport. The model probe uses the first 1,025 token IDs from the README at commit `ca5d8cd` with the local Qwen tokenizer. Both inputs and the model weight file are hash checked.

```sh
set -e
mkdir -p outputs/round116 evidence/round116
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
for mode in source dynamic mpsify TorchDevice; do python -B validation/round116/measure.py "$mode"; done
for mode in source dynamic; do
  python -B validation/round116/compare.py "$mode"
  python -B validation/round116/generate.py "$mode" stress
  python -B validation/round116/generate.py "$mode"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round116/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round116/package/wheels
python -B -m zipfile -e .cache/round116/package/wheels/metalport-*.whl .cache/round116/unpacked
PYTHONPATH=.cache/round116/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round116/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round116/wheel-tests.log 2>&1
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round116/native.py "$mode"
  PYTHONPATH=.cache/round116/unpacked .cache/round74/env/bin/python -B validation/round116/native.py "wheel-$mode"
done
python -B validation/round116/score.py
```

[Compare](compare.py) compiles the previous BF16 shader from the verified snapshot and prepares two identical page maps. Only the control disables splitting. Native SDPA receives dense contiguous inputs with expanded KV groups. The native control disables torch function overrides. Each case rotates all three paths, separating the first call and synchronizing before and after every trial. Each new paged invocation includes temporary allocation and the merge. The [irregular batch test](measure.py) also covers sparse page maps, packed inputs, FP16, FP32, caller buffers, windows and caps.

[Generate](generate.py) runs one 1,024-token native prefill and clones that cache before each trial. The timed section consumes the final prompt token and generates eight greedy tokens. Each paged path plans once per token, repacks each layer into reversed pages and writes NaN into unused positions. Cache errors cover only newly appended values. The previous algorithm uses the same implementation with the plan forced to a single interval. The native control runs outside MetalPort and supplies an all-valid mask for BF16. The stress run interleaves this control, the two paged paths and native unmasked BF16. It records per-trial finite checks, token IDs and hashes of logits and new cache entries.

Two exploratory runs before adding per-path diagnostic records failed repeatability or finiteness checks. Which path failed is unknown. The separate stress test and timed controls check reproducibility, with the original observation left open.
