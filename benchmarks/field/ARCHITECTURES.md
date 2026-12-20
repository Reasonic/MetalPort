# CUDA machine code across eleven targets on M5

MetalPort ran the [same 400 field kernels](README.md#cuda-panels) from standalone cubins and machine-only fatbins on one Apple M5. We tested two builds of PyTorch, 2.9.1 and 2.14.0, on macOS 26.6.2. Implicit MPS fallback was disabled. All numerical comparisons use [CPU reference calculations](numerical.py). The NVIDIA toolchain generated fixtures offline. An NVIDIA GPU never executed these images.

**U17 remains partial.** The results extend [the original SM89 test](SM89_FINAL.md) to ten additional targets. Recompiling the same inputs for another target measures compiler portability. The corpus still contains 400 distinct kernels. Tests cover selected single-entry binaries, instruction sequences, relocations and device functions. Arbitrary linking, unsupported instructions, NVIDIA fault behavior and driver parity remain open.

## What runs

- **SM70, 72, 75, 80, 86, 87, 89 and 90** use CUDA 12.6.77 NVRTC and the CUDA 12.6 assembler. The loader checks [target metadata](../../metalport/compiler/sass_targets.py), control flow, storage layouts, carry propagation and [Hopper-specific parameter handling](../../metalport/compiler/sass_hopper.py).
- **SM100, 101 and 120** use the CUDA 12.8.93 assembler. We first reassembled SM90 PTX and then generated fresh target-specific PTX 8.7 with NVRTC 12.8.93. The [Blackwell loader](../../metalport/compiler/sass_blackwell.py) checks the image and translates the machine instructions. The machine-only path has no embedded PTX to fall back to. The direct PTX tests are separate.
- [Input verification](architectures.py) checks source manifests, symbols, target and file digests. Each fatbin must unpack to the exact cubin tested independently. The machine tests also run 50 synthetic store probes, mutate their immediate values and reject corrupted images. These probes are separate from the 400 kernels.

## A missing write in ordered launches

A shortened output was accepted twice during the initial CUDA 12.8 run. On a third input, an update to one of 45 weights was missing. Repeating each of the first two input pairs 128 times in isolation failed to reproduce the problem. Alternating eight cases of the same weight-update kernel across three targets reproduced it reliably enough to test a fix.

| Experiment | Failed checks | What changed |
| --- | ---: | --- |
| Original, PyTorch 2.14 | 71 / 98,304 | Six nested loops on one physical thread |
| Completion check only | 10 / 16,384 | A missing acknowledgement prevented the staged writes from reaching the caller |
| Flattened loop plus check | 0 / 16,384 | One loop reconstructs all six coordinates in the same order |
| Same sequence as the original | 0 / 98,304 | Final implementation on PyTorch 2.14 |

The first and last rows cycle the second input in pairs 4, 20, 22, 31, 37, 60, 102 and 114 from seed 24100000. Each of 32,768 iterations covers SM101, SM100 and SM120 in that order. The shorter controls used SM100 and SM101 only. These are observed failure counts under load. The underlying cause of the early exit in Metal remains undetermined.

The [ordered launch path](../../metalport/compiler/launch.py) now requires a completion bit from the final instruction before it commits staged data. Fault bits still invalidate the entire transaction. [Regression tests](../../tests/test_field.py) check coordinate order in three dimensions and inject an interruption after a staged write.

A separate [stress run](../../evidence/field/architectures/guard-stress) covered both inputs in each of four pairs, all three Blackwell targets and both PyTorch builds. All **393,216 numerical launches** were exact. All **393,216 truncated launches** failed safely and preserved the complete backing allocation.

The [installed wheel](../../evidence/field/architectures/wheel-guards) repeated the pair starting at seed 24100040 with the same kernel in machine-only fatbins. Across the same three targets and two PyTorch builds, all 49,152 results were exact and all 49,152 truncated launches preserved the allocation. The verifier compares runtime and input hashes against the standalone cubin runs.

## Replay matrix

Each report records its own runtime hash. The final ordered-grid tests use the same runtime as the installed wheel. Earlier runs remain available to distinguish the original observations from the post-fix checks. Field counts include additional positive inputs when a fully masked pair cannot exercise the shortened-output check. The supplemental inputs are identified in each report.

| Panel | Pairs | First seed | Field launches | Guard checks | Controls |
| --- | ---: | ---: | ---: | ---: | ---: |
| [CUDA 12.6, eight targets](../../evidence/field/architectures/cuda126/audit.json) | 128 | 18200000 | 3,301,408 | 3,802,784 | 393,216 |
| [SM90 PTX to Blackwell](../../evidence/field/architectures/reassembled/audit.json) | 128 | 21600000 | 1,238,016 | 1,425,768 | 131,072 |
| [SM90 PTX to Blackwell, second pass](../../evidence/field/architectures/reassembled-replay/audit.json) | 32 | 25370000 | 309,504 | 356,592 | 0 |
| [Direct PTX 8.7](../../evidence/field/architectures/ptx87/audit.json) | 192 | 22900000 | 928,518 | 1,069,692 | 0 |
| [Eleven targets, before ordered-loop fix](../../evidence/field/architectures/recheck/audit.json) | 32 | 26850000 | 1,134,892 | 1,306,800 | 0 |
| [Eleven targets, after fix](../../evidence/field/architectures/ordered/audit.json) | 24 | 29530000 | 851,224 | 980,760 | 0 |
| [CUDA 12.8 machine code, after fix](../../evidence/field/architectures/cuda128/audit.json) | 128 | 24100000 | 1,238,028 | 1,425,816 | 655,360 |
| [Direct PTX 8.7, installed wheel](../../evidence/field/architectures/wheel-ptx87/audit.json) | 64 | 30496000 | 309,504 | 356,394 | 0 |

A numerical pass compares the full result with the CPU reference and checks untouched inputs. Each [guard check](guards.py) shortens the visible tensor at a known write, keeps the backing allocation intact and checks the entire allocation after rejection. Checks on smaller inputs do not establish general memory safety.

The two layouts sometimes had different maximum errors on floating-point atomic addition. [Order controls](architecture_order.py) alternate which layout runs first for 128 repeats per fixed input. The verifier requires variation within each layout, observed errors covering the original maxima and all samples within tolerance. The extra repetitions appear in the controls column only. The archive contains input hashes, counts and error reports, with no model weights or NVIDIA executables.

## Reproduce

From the checkout, run `python -m benchmarks.field.verify_ordered` to recount the [archived reports](../../evidence/field/architectures). It checks both builds, coverage, seed ranges, target identities, order controls and the 24 standalone and six packaged stress reports. It cannot recompute the original numerical outputs without the GPU and fixtures.

For an independent replay, follow [PTX generation](PTX.md#reproduce) and [binary assembly](BINARY.md#reproduce-the-test) with the pinned toolchain. For Blackwell, use the NVRTC 12.8.93 wheel checked by [nvrtc.py](nvrtc.py) and the matching `ptxas` and `fatbinary`. Example for SM101 from the repository root, with the assembler tools available in the build environment:

```bash
repo=$PWD
root=$repo/.cache/targets/sm101
mkdir -p "$root/ptx" "$root/bin"
python -m benchmarks.field.nvrtc "$root/ptx/primary.json" --compute 101 --ptx-dir "$root/ptx/primary"
python -m benchmarks.field.nvrtc "$root/ptx/reserve.json" --compute 101 --ptx-dir "$root/ptx/reserve" --reserve
(cd "$root/bin" && python "$repo/benchmarks/field/build_fatbins.py" "$root/ptx" --arch 101 --machine-only --native-ptx)
```

On the Mac, use fresh output paths for each build and seed. Use `--ptx-only` on a separate run to test direct PTX. For the SM90 reassembly experiment, generate both PTX panels with `--compute 90` and omit `--native-ptx` during assembly.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
python -m benchmarks.field.architectures "$root" replay.json --arch 101 --pairs 128 --seed 24100000
python -m benchmarks.field.guard_replay "$root" repeat.json --arch 101 --seed 24100040 --id 30 --repeat 8192
python -m benchmarks.field.guard_replay "$root" packaged.json --arch 101 --seed 24100040 --id 30 --repeat 4096 --layout native.fatbin
```

When the two layout maxima differ, run the control before verification. Keep the report name unchanged inside the `order` directory.

```bash
mkdir -p order
python -m benchmarks.field.architecture_order replay.json "$root" order/replay.json --repeat 128
python -m benchmarks.field.verify_architectures --root "$repo/.cache/targets" replay.json
```
