# Running textual PTX on Apple Silicon

MetalPort can now run a subset of CuPy applications that load a kernel from a `.ptx` file. The application can keep using `cupy.RawModule(path=...)` and `get_function(name)`. Enable the compiler when launching a trusted script.

```sh
python -m pip install '.[compiler]'
python -m metalport run --compiler --report report.json your_script.py
```

A successful import records `cupy/ptx`. Check for `compiler/llvm_metal` to confirm a kernel ran. The [small vector example](../../tests/test_ptx.py) includes the assembly and an MPS launch. Use the CUDA C++ source when available for broader coverage.

## M5 results

The same [two sets of real CUDA kernels](README.md#cuda-panels) went through two paths. The source path compiled CUDA C++ with Clang. For the PTX path, NVIDIA NVRTC 12.6.77 first generated PTX for compute capability 8.9. The replay loaded only those assembly files. All 400 SHA-256 digests match the original [primary](../../evidence/field/nvrtc.json) and [reserve](../../evidence/field/nvrtc-reserve.json) records. These tests reuse existing kernels.

| Panel | CUDA C++ passed | PTX passed | PTX rejected at import | PTX launches checked | Truncated outputs rejected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primary | 200 | 111 | 89 | 14,336 | 258 |
| Reserve | 200 | 129 | 71 | 16,512 | 282 |
| Total | 400 | **240** | **160** | **30,848** | **540** |

[Per-kernel measurements and diagnostics](../../evidence/ptx/m5.json) · [Launch runner](ptx.py) · [Numerical checks](numerical.py) · [Buffer checks](guards.py)

Each accepted kernel ran with 128 seeds starting at 5,601,000, alternating two input variants. Primary case 150 also exercised a second path. Each successful launch had to increment the LLVM Metal dispatch counter. We compared the results with CPU references on one 10-core M5 with 32 GB memory and implicit MPS fallback disabled. FP32 output tensors used absolute and relative tolerances of 0.00003. The largest observed absolute difference was 0.00000191. Other ordinary tensors were compared exactly.

For each changed output in the first two variants, the guard test shortened its view to exclude a known write and checked the full backing allocations byte for byte. Metal rejected 536 out-of-bounds accesses. Four launches failed earlier on buffer layout or alignment. All 540 left the buffers unchanged.

### Regression checks

The [validation summary](../../evidence/ptx/validation.json) records 775 passing tests from source and 775 from the installed wheel. The wheel reproduced the same 240 PTX imports on four other seeds, passed all 400 checks across the five compatibility suites and reran both CUDA C++ panels through both APIs. A separate regression checks that using a resident tensor cannot bypass the required size for a PTX parameter record, even when the kernel reads only its first field.

## What the compiler accepts

The [reader](../../metalport/compiler/ptx.py) parses a subset of [NVIDIA's PTX instructions](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html). It checks register definitions on incoming control flow paths, tracks pointer origins, verifies LLVM IR and uses the existing checked Metal backend. The CuPy adapter accepts a path alone, without build options or name expressions.

- One 64-bit-address entry per regular ASCII file up to 128 KiB. The reader recognizes selected targets from sm_70 through sm_90 and version headers 7.0–7.8 or 8.0–8.5.
- Selected register operations, global loads and stores, parameter records, FP32 arithmetic, branches and loops. Pointer arguments must resolve to MetalPort buffers.
- The largest rejection groups include unsupported module declarations, registers that alternate between addresses and integers, and incompatible element types. Approximate math instructions such as `ex2.approx.ftz.f32` also remain open.

This is a step toward U04 and U17. The original [CuPy source panel](../cupy/RESTORED.md) remains at 199 of 200 builds with caller context. The M5 tests do not establish CUDA driver behavior, NVIDIA numerical parity, or execution of cubins, fatbins or SASS. No NVIDIA GPU ran these tests.

## Reproduce

From the repository root, follow the [M5 setup](README.md#run-200-real-kernels-on-your-mac) and the [Docker image setup](../compatibility/README.md#reproduce-on-apple-silicon). Prepare the image and NVRTC wheel once. The compiler container runs offline. Use a new cache directory for each assembly export.

```sh
python -m benchmarks.field.run --fetch
python -m benchmarks.field.run --reserve --fetch
python -m pip download --only-binary=:all: --no-deps --platform manylinux2014_x86_64 --dest .cache/nvrtc-wheels 'nvidia-cuda-nvrtc-cu12==12.6.77'
cache=.cache/ptx
python -m benchmarks.field.nvrtc "$cache/primary.json" --ptx-dir "$cache/primary"
python -m benchmarks.field.nvrtc --reserve "$cache/reserve.json" --ptx-dir "$cache/reserve"
export PYTORCH_ENABLE_MPS_FALLBACK=0
python -m benchmarks.field.ptx outputs/ptx/local.json --cache "$cache" --seed 5601000 --count 128
python -m benchmarks.field.verify_ptx outputs/ptx/local.json
```

For an offline audit of the checked-in report, run `python -m benchmarks.field.verify_ptx`. This checks hashes, counts and per-kernel outcomes. It does not launch kernels.
