# Loop coverage, grouped queries and rank-local files

[Performance](../../PERFORMANCE.md#local-validation-after-v017) · [Results](../../evidence/round118/results.json) · [Checklist](../../CHECKLIST.md#round-118)

Use the [round 117 setup](../round117/README.md) for Qwen, the two competitor checkouts and the native build. The [round 100 setup](../round100/README.md) supplies the pinned DeepSeek layer data. The masking integration uses Transformers 4.57.3. Place [the pinned Liger utility module](https://github.com/linkedin/Liger-Kernel/blob/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/utils.py) under .cache/round48/liger/src/liger_kernel/ops. Its digest is checked before extraction. The previous runtime is the metalport directory from v0.17.

The compiler controls use Docker on Linux/amd64, Python 3.11 and pinned wheels. The Linux wheels stay outside the Mac environment. [NVIDIA compilation](nvrtc.py) and [Triton comparison](triton_check.py) check the wheel digests, then send only validation inputs and dependencies through stdin to network-disabled temporary containers. No NVIDIA GPU is required for these controls.

```sh
set -e
mkdir -p outputs/round118 evidence/round118 .cache/round118/before .cache/round95
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 GLOO_SOCKET_IFNAME=lo0
git archive v0.17 metalport | tar -x -C .cache/round118/before
docker pull --platform linux/amd64 python@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1
python -m pip download --only-binary=:all: --no-deps --platform manylinux2014_x86_64 --python-version 311 --dest .cache/nvrtc-wheels nvidia-cuda-nvrtc-cu12==12.6.77
python -m pip download --only-binary=:all: --no-deps --platform manylinux_2_27_x86_64 --platform manylinux_2_28_x86_64 --platform manylinux2014_x86_64 --python-version 311 --implementation cp --abi cp311 --dest .cache/round118/linux triton==3.5.1 numpy==2.2.6
python -B validation/round118/nvrtc.py
python -B validation/round118/triton_check.py
for script in kernels compare liger; do
  PYTHONPATH=.cache/round118/before:. python -B "validation/round118/$script.py" before
done
for mode in source dynamic mpsify TorchDevice; do
  python -B validation/round118/compare.py "$mode"
  python -B validation/round118/liger.py "$mode"
done
for mode in source dynamic; do
  for script in kernels raw suffix live disconnect pipeline; do
    python -B "validation/round118/$script.py" "$mode"
  done
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round118/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round118/wheels
python -m zipfile -e .cache/round118/wheels/metalport-*.whl .cache/round118/unpacked
PYTHONPATH=.cache/round118/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round118/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round118/wheel-tests.log 2>&1
for mode in source dynamic; do
  .cache/round74/env/bin/python -B validation/round118/native.py "$mode"
  PYTHONPATH=.cache/round118/unpacked .cache/round74/env/bin/python -B validation/round118/native.py "wheel-$mode"
done
python -B validation/round118/score.py
```

### Evidence boundaries

- [Kernel runs](kernels.py) time inline extension, CuPy, Triton and native MPS in that order within the arrays. The first sample is cold. Four extra pitched outputs use dyadic inputs for byte comparisons with the unmodified Triton function on CPU. The interpreter uses a NumPy storage adapter.
- [Grouped attention](compare.py) compares identical input digests and checks every output against FP64. [Qwen](suffix.py) uses the same tokenizer and tagged README input as round 117, extending to 1,032 tokens. Only the CPU attention reference replaces a function in the model module. The measured backend uses the Transformers registry.
- [Layer routing](live.py) prepares local expert files from the recorded V3 and R1 ranges. The setup fixture can access every file. The loader receives just the files assigned to that process. [Failure injection](disconnect.py) is confined to the loopback group.
- [Qwen stages](pipeline.py) split the checkpoint once before launching two processes. The temporary shards are removed on exit. The two ranks use CPU and MPS on one Mac. The four measured generations each include a prefill and seven cached calls.

### CUDA comparison awaiting hardware

The [RawKernel check](raw.py) compiles and synchronizes on the current stream, checking the output and both ends of an offset allocation on every launch. On a CUDA machine with CuPy, NumPy and CUDA PyTorch installed, run `python -B validation/round118/raw.py cuda` from the project root with the committed M5 evidence present and the output directory created. The CUDA branch requires a real device. It checks source, grids, input bytes and full result bytes against the M5 run and writes a separate external report. Only the source and dynamic MPS branches have run here.

### Independent-host path awaiting hardware

The pipeline runner also accepts a two-host `torchrun` launch with one MPS rank per Mac. This branch was not tested here. Run `python -B validation/round118/pipeline.py partition NEW_DIR` once to create a manifest and two files. Each host needs the manifest, its own numbered file, the same model configuration under .cache/ports/qwen and the same source and dependencies. Use a trusted private Gloo network and the correct interface on each host in place of loopback. For a two-node launch, the worker arguments are `validation/round118/pipeline.py external source STAGE_DIR`. The external output files are excluded from local scoring. Independent hardware and peer-failure evidence are still required before changing U16.
