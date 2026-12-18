# Running CUDA binaries on Apple Silicon

**If a CUDA 12.6 fatbin contains PTX, MetalPort can use it on the tested kernels.** With only NVIDIA machine code available, 21 of the same 400 kernels ran. The rest were rejected. This makes U17 partially supported.

## Try a file

With the optional compiler installed, use the existing CuPy call `cupy.RawModule(path="kernel.fatbin")` or `cupy.RawModule(path="kernel.cubin")`. Request the exact entry symbol with `get_function`. Run a trusted application with

```sh
python -m pip install '.[compiler]'
python -m metalport run --compiler --report report.json your_script.py
```

In the report, `cupy/fatbin_ptx` means the loader extracted embedded PTX. `cupy/sass` means the loader decoded machine instructions. `compiler/llvm_metal` counts Metal launches. No CUDA toolkit, Docker, source file or NVIDIA driver is needed at application runtime.

## Results on Apple M5

The installed MetalPort 0.33 development wheel ran on macOS 26.6.2 with PyTorch 2.9.1. Implicit MPS CPU fallback was disabled. The [50-round report](../../evidence/field/binary.json) records the software, inputs, file hashes, per-entry results and first reason for each rejection.

| Input supplied to CuPy | Passed | Metal launches | Short buffers rejected |
| --- | ---: | ---: | ---: |
| Uncompressed fatbin with PTX | 400/400 | 806 | 928 |
| Default compression with PTX | 400/400 | 806 | 928 |
| All images compressed with PTX | 400/400 | 806 | 928 |
| Standalone SM89 cubin | 21/400 | 42 | 42 |
| Fatbin with only SM89 machine code | 21/400 | 42 | 42 |
| **Total across repeated file layouts** | | **2,502** | **2,868** |

Each round checked four primary kernels and four reserve kernels from the [existing field panel](README.md#cuda-panels). Each kernel appeared in one round, in all five file layouts. Two input variants used seeds 931250 and 931251. Two kernels have extra call signatures. CPU references use the [same numerical rules as the assembly benchmark](PTX.md), including fused color conversion. The largest absolute error was 0.000003815 for embedded PTX and zero for the 21 machine-code kernels. Every short-buffer check verified the original allocation byte for byte after rejection.

The [runner](binary.py) reads reference PTX to check the fixture identity. Only the binary path reaches the loader. The standalone machine-code passes included indexed copies, fills, scaling, vector multiplication, diagonal writes and double-precision addition and multiplication. The same 21 passed in both machine-code layouts. This study reused fixed operator inputs. It gives no end-to-end model or NVIDIA performance result.

### How we checked that the machine code mattered

Each round also used a separate NVIDIA-assembled store kernel. The 50 synthetic cases varied the argument order, signed or unsigned bound check, immediate value and launch dimensions. Each ran twice, then ran twice more after changing only the immediate field of the MOV instruction. The outputs followed the changed bytes in every case. These **200 launches**, **200 short-buffer checks** and **100 rejected mutations** of the store opcode or argument descriptor are separate from the field totals.

### Remaining limits

The [fatbin reader](../../metalport/compiler/fatbin.py) accepts bounded CUDA 12.6 containers up to 16 MiB, up to 16 images, with one unambiguous embedded PTX profile or a single machine image. The existing 128 KiB PTX limit applies after decompression. In a mixed container the reader selects PTX and checks the machine image header. It cannot verify semantic equivalence between images.

The [SM89 translator](../../metalport/compiler/sass.py) reads the ELF entry, parameter bank and instructions. It emits checked intermediate assembly for the existing LLVM-to-Metal backend. Its supported subset has a single entry, a bounds check and a final store. It handles selected 32-bit word operations, paired registers, floating-point products and double arithmetic. A raw word carries no source type. Pass the correct scalar widths and buffer layouts. A Python float in a 32-bit machine-code slot is packed as FP32.

Of 379 rejected cubins, 135 first failed the parameter table check, 117 the code or symbol table check and 44 the parameter layout check. These are the first unmet requirements. Further instructions may also need support. General control flow, linking, arbitrary instructions, other GPU architectures, driver handles and device-side fault parity remain open. The M5 test used CPU references. No NVIDIA GPU ran these files.

## Regression checks

**Follow-up** · The [next compatibility build](PORTFOLIO.md) resolved the four PyTorch 2.14 failures below. The original results are retained for comparison.

The [five binary tests](../../tests/test_binary.py) passed on both PyTorch builds. On 2.9.1 the source and installed wheel each passed 872 tests and skipped one native stream test. On 2.14.0 the wheel passed that stream test, with 833 total passes, 36 skips and four failures. All four failures also reproduced on the unchanged starting commit `4011cff` under 2.14.0.

| Existing 2.14.0 failure | Check |
| --- | --- |
| `test_attention_grad.AttentionGrad.test_piecewise_score_cancellation` | Bias gradient at a score boundary |
| `test_attention_routes.AttentionRoutes.test_unmasked_dense` | Dense attention output |
| `test_fp8_storage.Storage.test_mps` | FP8 storage |
| `test_tiles.BlockFP8.test_codes_and_ties` | FP8 encoding and ties |

## Reproduce the test

First generate the two PTX directories and manifests using [the PTX instructions](PTX.md#reproduce). The following fixture build uses Linux x86-64 CUDA 12.6.85 `ptxas` and `fatbinary` from the CUDA 12.6.3 redistributable. Place those two executables under `.cache/binary/tools`. The tested `cuda_nvcc-linux-x86_64-12.6.85-archive.tar.xz` SHA-256 was `840deff234d9bef20d6856439c49881cb4f29423b214f9ecd2fa59b7ac323817`.

```sh
docker run --rm --platform linux/amd64 --network none \
  -v "$PWD/.cache/binary:/work" -v "$PWD/.cache/ptx:/inputs:ro" \
  -v "$PWD/benchmarks/field:/bench:ro" -w /work \
  python@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 \
  sh -ec 'export PATH=/work/tools:$PATH; python /bench/build_fatbins.py /inputs'
export PYTORCH_ENABLE_MPS_FALLBACK=0
python -m benchmarks.field.binary outputs/binary/local.json
python -m benchmarks.field.verify_binary outputs/binary/local.json --root .cache/binary
```

For an offline audit without cached binaries, run `python -m benchmarks.field.verify_binary`. This checks batch membership, reference names, hash syntax, launch counts and paired results. With `--root` it also rehashes the local files. Neither audit repeats GPU execution.
