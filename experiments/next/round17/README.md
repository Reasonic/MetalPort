# UniMatch and Swin2SR on the M5

These local experiments preserve the source code, checkpoints and input images. [lock.json](lock.json) records archive, Python source, fixture and checkpoint digests. Only use trusted local copies. The cache, models and outputs stay outside the distributable package.

## Setup

Use the Python 3.13.9 environment with PyTorch 2.9.1 and torchvision 0.24.1. Put the GitHub codeload archives for [UniMatch](https://github.com/autonomousvision/unimatch/tree/943a99006950ab6c84ea72a72beb147fdd03c19a) and [Swin2SR](https://github.com/mv-lab/swin2sr/tree/6f25d7689813f7dd12c5a212b638066fa71bc9e6) in `.cache/round17` as `uni.tgz` and `s2.tgz` with corresponding GitHub commit JSON files `uni.json` and `s2.json`. Verify digests, then extract regular files under the corresponding key without the archive prefix using the data-only tar filter. Use the checkpoint URLs in the lock and the filenames `flow.pth`, `stereo.pth` and `s2.pth`.

The isolated `deps` directory contains tensorboard 2.20.0, tensorboard-data-server 0.7.2, grpcio 1.76.0 and matplotlib 3.10.1. UniMatch imports an older Matplotlib function. The runner also reads [the prior fixtures](../round16/README.md) for timm 0.9.16, the two pinned competitor packages, and the SwinIR control. No PyTorch replacement is required.

## Run from the MetalPort root

Use an idle GPU. Preserve existing benchmark results. The runners skip complete status files on resume. For a new comparison, choose a fresh output and evidence directory in run.py.

```sh
python -B experiments/next/round17/run.py cpu
python -B experiments/next/round17/run.py initial other defaults
python -B experiments/next/round17/bench.py
python -B experiments/next/round17/score.py timing
python -B experiments/next/round17/calibrate.py
```

The first two commands run each original script with its normal device selection. CPU controls use the upstream CUDA-unavailable branch. Both MetalPort placement modes use the existing runtime. The first competitor pass disables implicit fallback. The defaults pass imports the shim first with fallback unset. All loads are weights-only. Model hooks check inputs, parameters, convolutions, linear layers and final outputs. The scoring script compares exported FLO, PFM and PNG files. It also checks that each successful GPU run reproduced the corresponding MetalPort artifacts.

The resident comparison loads exact CPU inputs captured by the CLI hooks before activating each runtime. The controls use the first DAVIS pair, the Middlebury pair and the third sorted Set5 image. Each worker loads the complete network before requesting GPU placement. This deliberately bypasses import and checkpoint errors. The scoped diagnostic enters `torch.device("mps")` around each source forward. The separate selector trial compares default and scoped factory placement with six alternating samples, then checks vertically flipped inputs held out of calibration. This checks numerical consistency under changed inputs. It does not measure task accuracy on unseen scenes.
