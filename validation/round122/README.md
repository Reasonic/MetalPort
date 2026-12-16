# MetalPort v0.20 compiler extensions

[Report](../../PERFORMANCE.md#compiler-extensions-on-m5) · [Saved measurements](../../evidence/round122/results.json) · [Regression cases](../../tests/test_compiler_advanced.py)

Run `python3 -B validation/round122/score.py --saved` from this checkout to verify the recorded cases and the runtime, test and validation hashes without a GPU. This checks the local revision that produced the file. To rerun older audits, use their matching revisions.

## Requirements

The M5 run used 32 GB of unified memory, PyTorch 2.9.1, Apple Clang 21 and llvmlite 0.48.0. Install the compiler and CUDA source extras described in the [compiler guide](../../COMPATIBILITY.md#experimental-compiler). Use the two pinned KernelBench files and download commands at the start of [round 113](../round113/README.md). The host probe checks their hashes. Use the isolated PyTorch build in [round 98](../round98/README.md) with llvmlite available for the native stream checks.

The offline controls use Docker with the cached Linux amd64 image and wheels described in [round 121](../round121/README.md). Both [Triton 3.5.1](offline.py) and [NVRTC 12.6.77](nvrtc.py) check the input wheel hash. The container runs with networking disabled. It receives kernel code and compiler inputs. It needs no tensor values or GPU. Recorded specialization runs reused local exports for identical requests. The worker below regenerates them.

## Source run

Use a clean checkout with the v0.19 tag and a fresh scratch directory. Run the baseline in the same environment as the new build. CUDA frontend diagnostics should identify the missing intrinsics. A sandbox failure to start Clang invalidates the comparison.

```sh
set -e
mkdir -p outputs/round122 .cache/round122/before
git archive v0.19 metalport | tar -x -C .cache/round122/before
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
dir=validation/round122
programs=.cache/round122/export.json
python3 -B "$dir/offline.py" --export > "$programs"
PYTHONPATH=.cache/round122/before python3 -B "$dir/before.py" "$programs"
python3 -B "$dir/nvrtc.py"
python3 -B "$dir/cuda122.py"
python3 -B "$dir/tiles.py" "$programs"
python3 -B "$dir/bundle.py" "$programs"
python3 -B "$dir/autotune.py" python3 -B "$dir/offline.py"
for trial in pilot repeat bench; do
    python3 -B "$dir/bench.py" "$programs"
    if [ "$trial" != bench ]; then
        cp outputs/round122/bench.json "outputs/round122/$trial.json"
    fi
done
for probe in host raw flex cache; do python3 -B "$dir/$probe.py"; done
for mode in source dynamic; do
    .cache/round74/env/bin/python -B "$dir/streams.py" "$mode"
    .cache/round74/env/bin/python -B "$dir/native.py" "$mode"
done
```

The original pilot and repeat ran before automatic selection was wired in. The current script adds an independent selection check after measuring each pair. Times vary with device conditions. Each trial uses its own inputs and output storage for the two implementations of the same product. Both receive identical argument values.

## Package and end-to-end checks

Use the full test dependencies in [round 113](../round113/README.md) and an isolated build directory. The wheel checks import from the extracted package first. The end-to-end caller uses the original round 121 exports. Use a fresh report path.

```sh
out=outputs/round122
pkg=.cache/round122
python3 -B -m unittest discover -s tests -v > "$out/tests.log" 2>&1
python3 -m pip wheel . --no-deps --no-build-isolation --no-index -w "$pkg/wheels"
python3 -B -m zipfile -e "$pkg"/wheels/metalport-*.whl "$pkg/unpacked"
python3 -B validation/round121/offline.py --export > "$pkg/previous.json"
export PYTHONPATH="$pkg/unpacked"
python3 -B -P -m metalport run --compiler --triton-exports "$pkg/previous.json" \
    --report "$out/cli.json" validation/round121/callers/end_to_end.py
PYTHONPATH="$pkg/unpacked:." python3 -B -P -c '
import metalport, pathlib, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round122/unpacked/metalport").resolve()
suite = unittest.defaultTestLoader.discover("tests")
raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
' > "$out/wheel-tests.log" 2>&1
for mode in source dynamic; do
    .cache/round74/env/bin/python -B "$dir/native.py" "wheel-$mode"
    .cache/round74/env/bin/python -B "$dir/streams.py" "$mode"
done
python3 -B "$dir/bundle.py" "$programs"
python3 -B "$dir/score.py"
```

The last command replaces the local evidence file after checking both build logs, the archived runtime, the extracted wheel and the measurements. The saved data includes the latest replay of each probe. The standalone scripts assert write isolation and failure behavior during execution. The offline audit checks only the fields retained in the JSON.
