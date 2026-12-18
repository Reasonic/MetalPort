# Running textual PTX on Apple Silicon

**400 of 400 NVIDIA-generated PTX files ran on an Apple M5**, up from [240 on the previous build](../../evidence/ptx/m5.json). This is a fixed test panel used during development. The results measure what the compiler handles on those workloads. Coverage on new projects is still unknown.

## Try it

If your application uses `cupy.RawModule(path="kernel.ptx")` and `get_function(name)`, keep those calls. From a trusted checkout, enable the compiler when launching the application.

```sh
python -m pip install '.[compiler]'
python -m metalport run --compiler --report report.json your_script.py
```

A successful import records `cupy/ptx`. Check for `compiler/llvm_metal` to confirm a launch. The [small example](../../tests/test_ptx.py) includes a PTX file and an MPS launch. The application does not need Docker, NVRTC or the original CUDA code to run these files.

## M5 results

We used the same [two sets of CUDA kernels](README.md#cuda-panels) as the original test. NVIDIA NVRTC 12.6.77 produced PTX for compute capability 8.9. The runner checks all 400 assembly SHA-256 hashes against the [primary](../../evidence/field/nvrtc.json) and [reserve](../../evidence/field/nvrtc-reserve.json) records. Each file must compile, launch on Metal and match independent CPU calculations. Implicit MPS CPU fallback was disabled.

| Panel | Earlier PTX passes | Current PTX passes | Numerical launches | Truncated outputs rejected |
| --- | ---: | ---: | ---: | ---: |
| Primary | 111/200 | 200/200 | 25,728 | 460 |
| Reserve | 129/200 | 200/200 | 25,856 | 470 |
| Total | 240/400 | **400/400** | **51,584** | **930** |

[Per-kernel measurements](../../evidence/ptx/full.json) · [Launch runner](ptx.py) · [Numerical checks](numerical.py) · [Buffer checks](guards.py) · [Offline audit](verify_ptx.py)

Each kernel ran with the original 128 seeds starting at 5,601,000. Two variants alternate. Primary case 150 exercises two paths and reserve case 58 exercises three. Each successful launch must increment the LLVM Metal dispatch counter. We ran on one 10-core Apple M5 with 32 GB memory. FP32 outputs use absolute and relative tolerances of 0.00003. The largest observed absolute difference was 0.00002289.

### Why the color conversion has two comparisons

In primary case 71, NVRTC combined multiplication and addition into four binary64 fused multiply-add instructions. A CPU implementation that rounds the multiplication separately can give a different byte after truncation. The [PTX runner](ptx.py) now calculates the four fused operations independently on CPU. The output must match every byte. The original [CUDA C++ reference](oracles.py) is unchanged.

The PTX output matched the fused reference exactly. Compared with the original unfused calculation, five of 58,368 bytes differed by one level across five launches. An [additional 64-seed run](../../evidence/ptx/rounding.json) included the seed that exposed the discrepancy. Two of 29,184 bytes differed from the unfused calculation by one level. That run also passed all 400 kernels, with 25,792 numerical launches.

### Failure handling and regression checks

For each changed output in the first two variants, the guard test shortened the view to exclude a known write. It compared every original allocation byte for byte after rejection. All 930 rejected launches left storage unchanged. The Metal backend reported 912 out-of-bounds accesses and two additional cases with both bounds and divergent-barrier errors. Sixteen launches stopped earlier on layout or alignment checks.

The [validation summary](../../evidence/ptx/full-validation.json) records 780 passing tests from source and 780 from the installed wheel. The wheel repeated the PTX panel with eight additional seeds, passed all 400 cases across the five compatibility suites and reran both CUDA C++ panels through both APIs.

## What changed

The [PTX reader](../../metalport/compiler/ptx.py) tracks buffer origins across pointer moves and selections, checks conditional register initialization and verifies LLVM IR before using the Metal backend. It handles selected vector transfers, saturating conversions, FP32 and binary64 operations, literal tables, per-thread arrays, barriers and shared memory. Recognized NVIDIA assertion failures abort the launch before staged outputs are committed. The [NVIDIA PTX instruction reference](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) documents the source instruction semantics.

The loader accepts regular ASCII files up to 128 KiB with 64-bit addresses. A module can contain up to 64 independent entries sharing version, target and address directives. Multiple entries cannot share global declarations. The loader validates the entire module before exposing functions. See the [multi-entry and packed integer results](EXTENDED.md). It recognizes selected targets from sm_70 through sm_90 and version headers 7.0–7.8 or 8.0–8.5. Use a path alone, without build options or name expressions. Unsupported instructions and storage layouts can still reject a module. Binary64 arithmetic uses checked emulation with restricted ranges. Device pointers require verified buffer ownership. Some pointer tables require an explicit MetalPort offset table.

See [CUDA binary results](BINARY.md) for embedded PTX and standalone machine code. Wider PTX coverage and NVIDIA device comparison remain open. No NVIDIA GPU executed this test. The original [CuPy source panel](../cupy/RESTORED.md) still has 199 of 200 builds with caller context. This PTX benchmark uses different files.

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
