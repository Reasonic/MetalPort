# Round 121 · LLVM and FX on Apple M5

[Recorded results](../../evidence/round121/results.json) include the source hashes, toolchain, device routes, numerical errors and per-launch latency samples. Recheck the saved evidence from this checkout without a GPU or a compiler.

```sh
python3 -B validation/round121/score.py --saved
```

## What ran

- The [baseline](before.py) uses the previous runtime with its optional source parser. A true value in `before` means the previous parser or import planner did not claim that input. The new tests use the original [CUDA](callers/prefix.cu) and [Python programs](callers/end_to_end.py) without project-specific registry entries.
- [Six CUDA kernels](kernels.py) run at three sizes with offset outputs, guard elements and complete coverage checks. The negative controls verify holes, aliasing, two invalid addresses, overlapping stores, missing synchronization, divergent barriers and loop exhaustion. [Contended atomics and runtime shared memory](atomics.py) add two kernels at three threadgroup sizes and 15 invalid calls. [NVRTC](nvrtc.py) compiles all eight sources to PTX for compute 75, 89 and 90. No NVIDIA code executes.
- [Triton](verify_triton.py) uses both an [ahead-of-time export](export.py) and launch-time specialization. The loop and reduction run with 0, 1 and 13 iterations at three sizes. Independent PyTorch CPU calculations check both results. The [local worker](offline.py) runs upstream Triton 3.5.1 in a network-disabled Linux container. It sends the compiler JIT definitions and scalar specialization metadata, with no model weights.
- [Extensions](extensions.py) exercise inline code, a source pair and two independent CUDA translation units behind one PyBind module. Two dependent kernels execute for each result. A conditional branch also returns the input without a launch. Negative controls include a write to caller-owned input and an uninitialized return.
- [CuPy](verify_cupy.py) executes runtime strings through RawKernel and RawModule. The [CLI example](callers/end_to_end.py) also passes resident PyTorch storage to CuPy and uses a single process for all five paths. It uses the default MPS queue.
- [Attention](attention.py) compares a FlexAttention import and an explicit compiled operation against independent FP32 PyTorch CPU softmax. This includes all-hidden rows, mixed KV orders, unequal projection widths, 1–129 queries and 33–4,287 keys. Logit computation, modifiers, normalization and value accumulation stay on Metal.
- [Vision](vision.py) reads the installed vLLM 0.35.0+cpu module at `vllm/models/deepseek_v4/common/ops/vision.py`. The worker compiles the original decorated functions with their source bodies intact. The test directly launches square, normalization and QK rotary at upstream block sizes 1,024 and 512. The wrapper's platform checks and DeepSeek model weights are outside this experiment. The normalization input and packed rotary input are independent. Rotated Q and K feed a separate FX-compiled attention operator. The test uses three token counts and three storage dtypes.

## Reproduce on MPS

Use an isolated environment with a CUDA-capable Clang frontend and PyTorch with Metal shader compilation. This run used Apple Clang 21, llvmlite 0.48.0 and an M5 with 32 GB. For the offline controls, provide the cached Linux amd64 Python image pinned in [offline.py](offline.py), the exact CPython 3.11 Linux Triton wheel in `.cache/round118/linux` and the pinned NVRTC wheel in `.cache/nvrtc-wheels`. The scripts check their hashes. Docker must already be running. No GPU passthrough is needed. The CUDA C++ compiler and the FX route do not require Docker.

```sh
python3 -m pip install '.[compiler,cuda-source]'
export PYTORCH_ENABLE_MPS_FALLBACK=0
export PYTHONPATH=.
mkdir -p outputs/round121
python3 -B validation/round121/kernels.py
python3 -B validation/round121/atomics.py
python3 -B validation/round121/nvrtc.py
python3 -B validation/round121/extensions.py
python3 -B validation/round121/verify_cupy.py
python3 -B validation/round121/attention.py
python3 -B validation/round121/offline.py --export > outputs/round121/export.txt
python3 -B validation/round121/verify_triton.py outputs/round121/export.txt
python3 -B validation/round121/verify_triton.py --jit python3 -B validation/round121/offline.py
python3 -B validation/round121/vision.py "$VISION_PY" python3 -B validation/round121/offline.py
metalport run --compiler --triton-worker validation/round121/offline.py validation/round121/callers/end_to_end.py
```

Set `VISION_PY` to the installed module above. Its SHA-256 is checked in [score.py](score.py). The original recording reused local compiler outputs for identical request hashes. For a standalone run the offline worker starts a container on each process-local cache miss. The performance table excludes the export step.

The complete audit additionally requires the previous runtime snapshot, source and extracted wheel test logs, route reports and both placements of the opt-in [native queue test](native.py). Those local build trees are excluded from the repository. Use `--saved` for the published evidence.
