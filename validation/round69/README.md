# Three-axis CUDA layouts and Wan controls

[Original probes](fixtures.py) · [Guards](../../tests/test_cuda_volume.py) · [Timings](../../PERFORMANCE.md#three-axis-cuda-launches) · [Evidence](../../evidence/round69/results.json)

Use the [round 51 Wan checkpoint, context and Diffusers installation](../round51/README.md), the [round 65 reference run](../round65/README.md), pycparser and the earlier competitor checkouts. Keep the round 68 runtime at .cache/round69/before/metalport for the before and scoring checks. Commands run from the repository root. The CPU denoiser control can take several minutes. Run it separately from GPU work.

```sh
set -e
mkdir -p .cache/round69 outputs/round69 evidence/round69
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PYTHONPATH=.cache/round69/before python -B validation/round69/measure.py before
for mode in source dynamic mpsify TorchDevice; do
    python -B validation/round69/measure.py "$mode"
done
for mode in cpu native source dynamic; do
    PYTHONPATH=.:.cache/t2v-env python -B validation/round69/wan.py "$mode"
done
PYTHONPATH=.:.cache/t2v-env python -B validation/round69/wan.py cpu trajectory
for device in cpu mps; do
    PYTHONPATH=.:.cache/t2v-env python -B validation/round69/trajectory.py "$device"
done
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round69/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round69/package/wheels
python -B -m zipfile -e .cache/round69/package/wheels/metalport-*.whl .cache/round69/unpacked
PYTHONPATH=.cache/round69/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round69/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round69/wheel-tests.log 2>&1
python -B validation/round69/score.py
```

The [microbenchmarks](measure.py) launch three literal RawKernel programs through the same caller in each placement. They allocate outputs once and reset them to NaN before timing. Synchronized timings put direct PyTorch MPS first and translation second in the saved arrays. Execution order alternates. First and last results must match NumPy exactly. The separate tests cover all 15 ordered subsets of three read axes and all six full write permutations.

The [first-step check](wan.py) runs the unchanged 30-block denoiser at timestep 999 with the positive and negative prompt embeddings of the earlier sailboat case. It saves block outputs on both branches at indices 0, 14 and 29 plus both predictions, guidance and the next latent. Both MetalPort modes use the same CUDA-facing placement function. Their extra FP32 guidance kernel runs on the two actual predictions after the stock scheduler step. It cannot change the trajectory. The [scorer](score.py) checks exact agreement against native MPS separately from CPU error measurements.

The CPU control starts with the same BF16 weights and rounded model inputs. Hooks expand one transformer block at a time to FP32 on CPU and restore BF16 afterward. There is no change to source files or checkpoints. The [extended run](trajectory.py) checks the repeated first step before continuing on CPU with FP32 latent inputs for the remaining 19 steps. It decodes the same latent with the original FP32 VAE on CPU and MPS in separate processes. Compare the exported frames 0, 8 and 16 with the originals in outputs/round65. Numerical checks alone cannot establish visual quality.
