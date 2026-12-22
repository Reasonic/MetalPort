# Paired CUDA C++ and Triton checks

On an Apple M5, **184 of 184 FP32 cases** agreed with an RTX 4070 Laptop GPU and independent CPU formulas. Each case pairs one upstream entry with one input and launch configuration. Both Mac PyTorch builds passed separately. These are correctness tests. They measure neither model quality nor inference speed.

| Area | Upstream entries | Development | Reserved | Additional challenge | Total per Mac build |
| --- | ---: | ---: | ---: | ---: | ---: |
| U02 · Triton | 17 | 40/40 | 20/20 | 8/8 | 68/68 |
| U01 · CUDA C++ | 29 | 68/68 | 28/28 | 20/20 | 116/116 |
| Total | 46 | 108/108 | 48/48 | 28/28 | 184/184 |

The maximum absolute difference from the 4070 was **4.77 × 10⁻⁷**. The largest difference from the CPU formulas was **1.56 × 10⁻⁶**. See the [per-case records](../../../evidence/field/compiler_pair/), [primary source manifest](lock.json) and [additional source manifest](transfer.json).

## What changed

| Path on M5 | First measurement on PyTorch 2.9.1 | After changes on 2.9.1 and 2.14.0 |
| --- | ---: | ---: |
| U02 · MPS tensor blocks, development only | 0/40 | 40/40 |
| U02 · native Metal from Triton LLVM, primary set | 44/60 | 60/60 |
| U02 · native Metal from Triton LLVM, additional set | Stopped on first backward case | 8/8 |
| U01 · CUDA C++ to Metal, development only | 60/68 | 68/68 |

The first column records different stages of development. The original tensor-block executor rejected the new development cases. The native baseline came later and already passed 44. Both Triton paths now pass all 68 inputs. Running the same inputs twice contributes **zero** extra cases to 184.

### U02 · Triton

The [TritonBench sources](https://github.com/thunlp/TritonBench/tree/603e28a5050e8c268f6883a69709d477a272d49a/data/TritonBench_G_v1) cover forward and reverse scans, diagonal state-space recurrences, softmax, RMSNorm, layer normalization, SwiGLU, L2 normalization and square. Two softmax files use the same function name. The file and entry together identify the program.

* **Tensor blocks.** MetalPort evaluates bounded scalar control and addresses on the host. PyTorch executes the tensor work on MPS. The new path handles prefix masks, strided and wrapped addresses, 1D blocks, cumulative sums and selected reductions. Unpadded scan kernels run on full blocks. The harness rejects missing fill values on partial loads. Separate tests use odd widths and padding.
* **Device functions and updates.** A later [SwiGLU test](transfer.py) calls the original Python forward and backward wrappers, including their launch settings, on both GPUs. A leaf JIT function computes the activation. The backward caller overwrites two inputs. MetalPort checks unique storage, matching contiguous reads and writes per program, and disjoint writes across the grid. It snapshots aliased results before committing. The test checks buffer identity and both gradients.
* **Native Metal.** The 4070 compiled and ran 60 matching Triton 3.5.1 specializations for SM89 with one warp, three stages and FP fusion enabled. Both Mac runs consumed the same exported LLVM archive. Full-warp shuffles now honor boundary lanes. Typed shared copies preserve 32-bit storage, including zero-filled copies. Packed tiles track initialization within the threadgroup memory budget. Large unrolled kernels share checked memory routines. This reduced the largest forward scan shader from 989,014 to 365,406 bytes. Copies remain synchronous.
* **Four-warp specializations.** The [additional native test](native_transfer.py) runs the underlying upstream JIT functions on the RTX 4070 at widths 7, 32, 63 and 129. It compares against the original wrapper controls and exports the actual LLVM and alignment requirements. On M5, the first backward launch used to fail the overlap check because some lanes repeated reads from a buffer that another lane updated. The compiler now drops repeated lanes only for straight-line programs where the lane bits used for addresses and values are independent of the replica index, every store excludes the replicas and no synchronization or shared state is involved. [Negative tests](../../../tests/test_compiler_pair.py) exercise duplicate writers, cross-program conflicts, non-replicated addresses and malformed guards. The reference tolerances are unchanged.
* **Callers.** Six more original Python wrappers ran three times each on M5 against PyTorch CPU results. The run recorded 56 tuning trials and four cache hits per build. Trials use isolated buffers and require bitwise agreement. These 18 calls are separate from the paired GPU count.

Try `python -m metalport run --compiler --triton-blocks benchmarks/field/compiler_pair/example.py` with the [included script](example.py). The Python equivalent is `use_compiler(triton_blocks=True)` inside a MetalPort-enabled inference session. See the [compiler options](../../../COMPATIBILITY.md).

### U01 · CUDA C++

The [llm.c sources](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a/dev/cuda) cover attention, permutations, softmax, normalization, loss, matrix multiplication, embedding gradients, AdamW, GELU, embedding lookup, residual addition and a shared-memory bias gradient.

The original eight failures were four cases with a continued assignment and four missing cooperative-group metadata. MetalPort now computes 3D block ranks and 32-thread tile ranks and sizes, rejects incomplete groups, and handles scalar streaming load and store hints. It accepts bounded numeric math macros such as the GELU scale.

[The harness](cuda_panel.py) extracts unedited kernel bodies, adds C linkage and supplies the required declarations, FP32 typedef, constants and original warp helpers where applicable. CuPy uses NVRTC or nvcc for cooperative groups. MetalPort translates the same entries through Clang and LLVM. This exercises isolated device code with test launchers. It does not build the complete llm.c application.

## How the panel was selected

We checked the pinned paths and SHA-256 hashes against MetalPort's tracked benchmarks, tests, validation and evidence at `d423853`. None matched. Other files from TritonBench were already used. The 12 reserved entries were separated from the initial development runs. Some share files with development kernels. We inspected source for fixture design. The native replay used all primary Triton entries during development. The seven additional entries were selected later and informed further changes. This is a targeted engineering sample with four inputs per entry. It cannot estimate the success rate for arbitrary repositories.

The primary Triton harness isolates the JIT definition and supplies a fixed schedule. The separate caller tests retain the wrappers and omit module-level demos. Each GPU receives identical input bytes and scalars, verified by SHA-256. The harness checks all outputs with absolute and relative tolerances of 0.00003, verifies untouched inputs and padding exactly, and checks negative infinity positions. CUDA C++ buffers also have 32 trailing guard elements. Implicit MPS fallback was disabled.

## Reproduce

Run from the repository root. The offline check uses only Python. Add `--inputs` with NumPy and PyTorch installed to rebuild the input digests. The verifier checks the recorded data for consistency. A fresh GPU run requires both machines.

```sh
python benchmarks/field/compiler_pair/verify.py
python benchmarks/field/compiler_pair/verify.py --inputs
```

For a fresh run, set up MetalPort with the compiler dependencies on the Mac. The reference system used WSL2, PyTorch 2.9.1+cu128, Triton 3.5.1, CuPy 13.6 and CUDA 12.8. The Mac ran PyTorch 2.9.1 and 2.14.0 in separate environments on the same physical M5. Run the following setup on both hosts. Only use trusted sources and exports.

```sh
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0
b=benchmarks/field/compiler_pair
d=.cache/rtx/compiler_pair
mkdir -p "$d"
python "$b/panel.py" fetch
python "$b/transfer.py" fetch
```

On the RTX 4070 Laptop GPU, generate reference arrays and run the native specializations.

```sh
python "$b/panel.py" U02 cuda all "$d/U02-cuda.json"
python "$b/native.py" cuda "$d/native-cuda.json"
python "$b/panel.py" U01 cuda all "$d/U01-cuda.json"
python "$b/transfer.py" cuda "$d/transfer-cuda.json"
python "$b/native_transfer.py" cuda "$d/native-transfer-cuda.json"
```

Copy `U02.npz`, `U01.npz`, `transfer.npz`, `llvm.json.gz`, `transfer-llvm.json.gz` and the five CUDA reports from that directory to the same relative directory on the Mac. Check both archive hashes against the corresponding native reports. Run once per Mac environment.

```sh
set -e
v=$(python -c 'import torch; print(torch.__version__)')
for area in U02 U01; do
  for group in main reserve; do
    python "$b/panel.py" "$area" mps "$group" "$d/$area-$group-$v.json"
  done
done
python "$b/native.py" mps "$d/native-$v.json"
python "$b/callers.py" "$d/callers-$v.json"
python "$b/transfer.py" mps "$d/transfer-$v.json"
python "$b/native_transfer.py" mps "$d/native-transfer-$v.json"
```

After both builds finish, run `python "$b/verify.py" --inputs --run-dir "$d"` to check the new reports against each other and the local archives. Historical baselines are excluded in this mode.

The downloaded code, compiled archive and reference arrays stay outside Git. The historical baseline files are retained for comparison. General Triton synchronization, arbitrary tuning policies, unrestricted CUDA control flow, external SDKs and device linking remain open.
