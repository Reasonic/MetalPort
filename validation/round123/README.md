# Compiler transfer after v0.20

[Measurements](../../evidence/round123/results.json) · [Report](../../PERFORMANCE.md#compiler-transfer-and-direct-cache-reads) · [Regression cases](../../tests/test_compiler_transfer.py)

Run `python3 -B validation/round123/score.py --saved` on the [round 123 baseline](https://github.com/Reasonic/MetalPort/tree/279b3027766605aafc78158c0b2a73824c14ff66) to check the saved metrics and file hashes offline. The audit checks the recorded measurements. The GPU probes also assert numerical tolerances, aliasing and unchanged storage during execution.

## What the probes cover

- [Warp operations](warp.py) compare votes, compaction, elected values and split masks against CPU indexing. [NVRTC](nvrtc.py) checks the same sources without NVIDIA execution.
- [Rectangular products](matrix.py) select FP16 and BF16 versions from the same file. BF16 inputs include magnitudes beyond the FP16 range. [Dynamic products](dynamic.py) vary all three dimensions at runtime. Two stage counts, two tile sizes, two precisions and three shapes give 24 runs.
- [MTP](mtp.py) reads the installed vLLM 0.35.0+cpu module at `vllm/models/deepseek_v4/common/ops/fused_mtp_input_rmsnorm.py`. It selects two static JIT methods by qualified name and includes their original module helper. The worker receives dedented functions and compiler arguments. This exercises the kernels independently of the vLLM scheduler and full model. The pinned file hash is enforced. Nonzero token positions are multiples of 2³³, so truncating to 32 bits changes the output.
- [Dispatch](dispatch.py) exercises a two-output inline extension and a separate C++ and CUDA project with nested headers. [Interop](interop.py) tests shared storage, explicit copies, alias rejection and offset inputs. A direct PyTorch 2.9.1 MPS probe involving views exited with signal 11. The precise failing view was not isolated. The adapter only exports nonempty, contiguous, zero-offset arrays. Make an explicit dense copy for other layouts.
- [Indexed attention](indexed.py) checks dynamic relative-position tables, document masks, negative indices, hidden rows and recovery after invalid indices. [Cache timings](pages.py) compare the entire public call, including explicit synchronization. Only the baseline writes local reference tensors. Source and wheel compare outputs, LSE and the complete key and value allocations.
- The [combined script](callers/pipeline.py) imports no MetalPort code. Run from the project root to resolve its sibling modules. It combines template dispatch, headers, a CUDA shuffle, DLPack, a BF16 Triton product and a computed attention bias.

## Reproduce on an M5

Use the [v0.20 environment and offline tools](../round122/README.md), a fresh scratch directory and the v0.20 tag. Set `MTP` to the installed module described above. Use trusted sources and exports throughout. Local measurements reused compiler outputs by request digest. A fresh run starts an offline container per uncached specialization.

```sh
set -e
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 PYTHONPATH=.
dir=validation/round123
pkg=.cache/round123
out=outputs/round123
mkdir -p "$pkg/before" "$out"
git archive v0.20 metalport | tar -x -C "$pkg/before"
python3 -B "$dir/offline.py" --export > "$pkg/programs.json"
PYTHONPATH="$pkg/before" python3 -B "$dir/before.py" "$pkg/programs.json" "$MTP"
PYTHONPATH="$pkg/before" python3 -B "$dir/pages.py" before
python3 -B "$dir/pages.py" after
python3 -B "$dir/nvrtc.py"
python3 -B "$dir/warp.py"
python3 -B "$dir/matrix.py" "$pkg/programs.json"
python3 -B "$dir/dynamic.py" python3 -B "$dir/offline.py"
python3 -B "$dir/mtp.py" "$MTP" python3 -B "$dir/offline.py"
python3 -B "$dir/indexed.py"
for mode in source dynamic; do
    python3 -B "$dir/dispatch.py" "$mode"
    python3 -B "$dir/interop.py" "$mode"
    python3 -B -m metalport run --compiler --placement "$mode" --triton-exports "$pkg/programs.json" \
        --report "$out/cli-$mode.json" "$dir/callers/pipeline.py"
    .cache/round74/env/bin/python -B "$dir/native.py" "$mode"
done
```

## Package checks

Keep the same variables and use the full test dependencies from [round 113](../round113/README.md). Use the separate [native build](../round98/README.md) for the queue tests. The local test wheel is a development build from the source tree. Its package version matches v0.20.

```sh
python3 -B -m unittest discover -s tests -v > "$out/tests.log" 2>&1
python3 -m pip wheel . --no-deps --no-build-isolation --no-index -w "$pkg/wheels"
python3 -B -m zipfile -e "$pkg"/wheels/metalport-*.whl "$pkg/unpacked"
export PYTHONPATH="$pkg/unpacked"
PYTHONPATH="$pkg/unpacked:." python3 -B -P -c '
import metalport, pathlib, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round123/unpacked/metalport").resolve()
suite = unittest.defaultTestLoader.discover("tests")
raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
' > "$out/wheel-tests.log" 2>&1
python3 -B "$dir/pages.py" wheel
for mode in source dynamic; do
    python3 -B -P -m metalport run --compiler --placement "$mode" --triton-exports "$pkg/programs.json" \
        --report "$out/wheel-cli-$mode.json" "$dir/callers/pipeline.py"
    .cache/round74/env/bin/python -B "$dir/native.py" "wheel-$mode"
done
python3 -B "$dir/score.py"
```

The last step replaces the saved evidence with the latest measurements. The test logs, Linux compiler wheels, LLVM exports, installed third-party modules and baseline tensors stay outside the repository.
