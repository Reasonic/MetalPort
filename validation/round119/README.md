# Packed experts, long-context decode and kernel translation

[Measurements](../../PERFORMANCE.md#round-119-on-m5) · [Evidence](../../evidence/round119/results.json) · [Checklist](../../CHECKLIST.md#round-119)

Run from the repository root with the Python dependencies for [round 118](../round118/README.md) including pycparser and PyTorch. The offline audit checks runtime digests, compiler metadata, saved results, source hashes, paired samples and derived metrics. It uses the archived reports and does not run a model or launch Docker.

```sh
PYTHONPATH=. python -B validation/round119/score.py --saved
```

## Current implementation

Use the same pinned Qwen checkpoint and tokenizer, Transformers 4.57.3, [DeepSeek layer inputs](../round100/README.md), competitor checkouts and native test interpreter as in round 118. Place [the pinned Liger softmax module](https://github.com/linkedin/Liger-Kernel/blob/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/softmax.py) at .cache/round48/liger/src/liger_kernel/ops/softmax.py. The digest is enforced. The suffix probe reads the README at Git revision ca5d8cd. Fetch that history for shallow checkouts. Run the Docker image and wheel preparation steps from [round 118](../round118/README.md) before the offline compiler probes. Keep those Linux wheels separate from macOS Python.

```sh
set -e
mkdir -p outputs/round119 .cache/round119 .cache/round95
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 GLOO_SOCKET_IFNAME=lo0
python -B validation/round119/nvrtc.py
python -B validation/round119/triton_check.py
python -B validation/round119/mixed.py
for mode in source dynamic mpsify TorchDevice; do
  python -B validation/round119/compare.py "$mode"
  python -B validation/round119/rows.py "$mode"
done
for mode in source dynamic; do
  for device in cpu mps; do
    python -B validation/round119/interpreter.py "$mode" "$device"
  done
  for script in multi pages suffix bank live pipeline disconnect; do
    python -B "validation/round119/$script.py" "$mode"
  done
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round119/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round119/wheels
python -m zipfile -e .cache/round119/wheels/metalport-*.whl .cache/round119/unpacked
PYTHONPATH=.cache/round119/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round119/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round119/wheel-tests.log 2>&1
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round119/native.py "$mode"
  PYTHONPATH=.cache/round119/unpacked .cache/round74/env/bin/python -B validation/round119/native.py "wheel-$mode"
done
```

The [bank probe](bank.py) reuses the round 68 layer harness and supplies the three weight names to the loader. Its temporary override changes only that argument. The model source and checkpoint stay intact. The [local routing test](live.py) includes a setup fixture that sees all the files. Each owner receives only the assigned expert paths. [Pipeline](pipeline.py) and [disconnect](disconnect.py) use loopback processes. Run the disconnect probe only in a dedicated test group. It deliberately exits one of its own workers.

The [page comparison](pages.py) includes output, log normalizer and scratch reuse checks. The [Qwen suffix](suffix.py) runs a fixed teacher-forced input, with an independent double-precision attention function in the reference run. The other layers retain their usual precision. The separate pipeline test uses autoregressive generation.

## Historical controls

The saved round 118 runtime was placed at .cache/round119/before/metalport before editing. It differs from the v0.17 release. With that snapshot available, run compare.py, multi.py and rows.py with argument `before` and `PYTHONPATH=.cache/round119/before:.`. This tests the earlier rejections and matched timing controls.

**Crash warning** — The default [mixed mask test](mixed.py) runs the current path only. Its optional `--include-crash-control` mode can crash an isolated subprocess on the earlier PyTorch SDPA path. This historical diagnostic is unnecessary for testing the current implementation. The two mixed per-head cases were excluded from matched speed ratios.

The staged and interpreted files record intermediate development measurements captured before direct offsets and Metal row generation. They are historical controls. The no-argument score.py rebuilds the evidence only on the original workspace with those records, the isolated crash report, the round 118 snapshot, test logs, extracted wheel and raw interpreter data present. On other machines use the current probes above for fresh measurements. Keep those separate from the archived audit.
