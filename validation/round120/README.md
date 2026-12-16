# Two-rank DeepSeek, mixed attention layouts and kernel translation

[Results](../../evidence/round120/results.json) · [Timings](../../PERFORMANCE.md#round-120-on-m5) · [Checklist](../../CHECKLIST.md#round-120)

Use the [round 119 environment](../round119/README.md) and [round 118 offline compiler setup](../round118/README.md). The installed PyTorch MPS build, the separate native build and the Linux wheels are different environments. The local checks used one 32 GB M5. Run from the repository root. The report audit requires the Python project dependencies, including the optional CUDA source parser. It checks recorded measurements and source digests without starting new jobs.

```sh
PYTHONPATH=. python -B validation/round120/score.py --saved
```

## Inputs and protocol

- [Transformer](transformer120.py) uses [upstream DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3/tree/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference) with the checkpoint ranges from [round 100](../round100/README.md). The small end-to-end test uses four layers, two prompts and deterministically initialized weights. The separate pretrained layer 3 tests use synthetic hidden states, actual weights and upstream routing. The CPU reference uses explicit attention and expert arithmetic. Loading and data preparation are outside the measured forward passes.
- [Gloo validation](failures.py) runs three dedicated loopback processes. It deliberately disconnects one of its own workers. It also tests mismatched layouts, dtypes, counts, async flags, overlapping buffers and collective order, followed by a valid gather and sum.
- [Asymmetric layouts](layouts.py) exercise both KV orders, including offset storage. The earlier adapter is probed for eligibility without entering native mixed-mask SDPA. [Query tiles](tiles.py) force both variants outside timed regions, including the eight masked two-query cases excluded from the new default. [Pretrained projections](mla.py) use the upstream MLA weights, synthetic inputs, a 2,049-position history and a three-query causal suffix. Only the attention calculation is timed.
- [CUDA](helpers.py) checks five lengths and three interfaces, including writes into offset buffers. The [NVRTC control](nvrtc.py) compiles the measured CUDA source and a second variant to PTX. The [Triton control](triton_check.py) compiles three signatures for SM89 and runs the upstream CPU interpreter for FP16. [Mixed precision](norm.py) checks output rounding against FP64 and exact padding. Neither container runs on NVIDIA hardware.
- The compiler checks use temporary offline Linux containers. No user model or checkpoint is passed to them. Only the validation script, kernel source and pinned wheel dependencies enter the containers.

## Reproduce

```sh
set -e
mkdir -p outputs/round120 evidence/round120 .cache/round120/before .cache/round95
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 GLOO_SOCKET_IFNAME=lo0
git archive v0.18 metalport | tar -x -C .cache/round120/before
python -B validation/round120/nvrtc.py
python -B validation/round120/triton_check.py
PYTHONPATH=.cache/round120/before:. python -B validation/round120/norm.py before cpu
for script in helpers layouts; do
  PYTHONPATH=.cache/round120/before:. python -B "validation/round120/$script.py" before
done
for mode in source dynamic; do
  for device in cpu mps; do
    python -B validation/round120/norm.py "$mode" "$device"
  done
  for script in transformer120 failures helpers layouts tiles mla; do
    python -B "validation/round120/$script.py" "$mode"
  done
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round120/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round120/wheels
python -m zipfile -e .cache/round120/wheels/metalport-*.whl .cache/round120/unpacked
PYTHONPATH=.cache/round120/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round120/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round120/wheel-tests.log 2>&1
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round120/native.py "$mode"
  PYTHONPATH=.cache/round120/unpacked .cache/round74/env/bin/python -B validation/round120/native.py "wheel-$mode"
done
python -B validation/round120/score.py
```
