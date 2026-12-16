# Replaying the vision and interpolation tests

Run from the repository root on an idle Apple silicon Mac. The [results](../../PERFORMANCE.md#vision-and-frame-interpolation) were collected with Python 3.13.9, PyTorch 2.9.1, torchvision 0.24.1 and the same NumPy, Pillow and einops environment as the [earlier kernel tests](../../experiments/next/round18/README.md). Upstream sources, weights, images and generated files stay local. Review third-party code and licenses before running any project. Use a fresh workspace for a new measurement. The scripts reuse existing status files, including failures.

## Inputs

Use the [lock file](lock.json) to verify the exact revisions and digests. Keep the following under `.cache/round19`.

* Save the GitHub codeload archives for [Softmax Splatting with CuPy](https://github.com/sniklaus/softmax-splatting/tree/0d1e3c5a9748bb553ac00a4d35e35a3afbb60133), [the later PyTorch revision](https://github.com/sniklaus/softmax-splatting/tree/1f3cdf3f645e063d14f48640ccb47086836cd4e1) and [NVIDIA MambaVision](https://github.com/NVlabs/MambaVision/tree/7860a506b2eb844eaaae676f08461ce8c3c26f43) as `cuda.tgz`, `splat.tgz` and `vision.tgz`. Extract each under its respective `cuda`, `splat` or `vision` directory, retaining the top-level archive folder. Use a data-only extraction filter.
* Save the [official LF checkpoint](https://content.sniklaus.com/softsplat/network-lf.pytorch) as `softsplat-lf`. The harness copies it into an isolated Torch Hub cache. The old upstream script uses an HTTP URL, so populate the cache over HTTPS before execution. The RubberWhale and Grove2 triplets are from the CuPy archive's Middlebury directory. Both interpolation revisions read the same two endpoints. The vision loader uses the first frame of each pair, with a placeholder class.
* Save the original training checkpoint archives for [T](https://huggingface.co/nvidia/MambaVision-T-1K/tree/b1de77e17599566d98efb701c0231b1095dc3a67) and [T2](https://huggingface.co/nvidia/MambaVision-T2-1K/tree/07f24ef79f4546003687f3aa6e6c842832d0326b) as `tiny.pth.tar` and `tiny2.pth.tar`. Save the matching Hugging Face API responses with blob metadata as `tiny.json` and `tiny2.json`. Use the model IDs, revisions and filenames in the lock.
* Save the [timm 1.0.15](https://pypi.org/pypi/timm/1.0.15/json) and [1.0.32](https://pypi.org/pypi/timm/1.0.32/json) metadata as `timm.json` and `timm-alt.json`. Download the matching wheels and install them separately with pip's `--no-deps --no-index --target` into `deps` and `alt`, respectively. Install their normal dependencies in the test environment. Keep the [earlier comparison packages](../../experiments/next/round15/README.md#compare-runtimes) in `.cache/compare`. For the baseline, install the v0.15 tag's wheel into `.cache/release-015/installed`.
* The main validation uses `--workers 0 --no-prefetcher` with timm 1.0.32. The NVIDIA release pins 1.0.15, which rejected zero workers and encountered checkpoint metadata restrictions. With one worker, the child reimported a CUDA module outside MetalPort. The `plain` recheck uses timm's own weights-only loader. Other vision trials permit the pinned checkpoints' argparse.Namespace metadata in the isolated process. None disable weights-only loading.

## Unchanged scripts

The launcher checks pins and prepares fixtures with no arguments. Cases run sequentially in separate processes. The `compiler` and `plain` trials leave torch.compile at its default. The other trials use eager execution. The `defaults` checks import each competitor first with the MPS fallback variable unset. Only the strict runs count toward measured MPS support.

```sh
python -B validation/round19/run.py
python -B validation/round19/run.py release:cuda,tiny,tiny2:source,dynamic release_checked:tiny,tiny2:source,dynamic release_valid:tiny,tiny2:source,dynamic release_alt:tiny,tiny2:source,dynamic
python -B validation/round19/run.py scan:tiny:source,cpu strict:cuda,tiny,tiny2,splat:mpsify,TorchDevice compare:tiny,tiny2:mpsify,TorchDevice
python -B validation/round19/run.py defaults:cuda,tiny,tiny2,splat:mpsify,TorchDevice
python -B validation/round19/run.py native:splat:cpu native:splat:cpu:Grove2
python -B validation/round19/run.py current:tiny,tiny2:cpu,source,dynamic plain:tiny,tiny2:source,dynamic
python -B validation/round19/run.py current:cuda:cpu,source,dynamic current:cuda:cpu,source,dynamic:Grove2
python -B validation/round19/run.py current:splat:source,dynamic current:splat:source,dynamic:Grove2 compiler:splat:source,dynamic
python -B validation/round19/run.py tuned:cuda:source tuned:cuda:source:Grove2
```

The recorded `native/splat` MPS failure came from the intermediate build before the grid projection was added. The CPU control still executes the upstream grid operator. To run a single MambaVision script directly with the local package installed, set `PYTHONPATH` to the absolute path of the isolated `alt` directory and use the original script from its `mambavision` directory.

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 metalport run --placement source validate.py --model mamba_vision_T --checkpoint ../../../tiny.pth.tar --data-dir ../../../data --no-prefetcher --workers 0 --batch-size 1
```

## Timing and scoring

```sh
python -B validation/round19/bench.py 3
python -B validation/round19/bench.py calibrate
python -B validation/round19/score.py
python -B validation/round19/regress.py
```

The assisted benchmark binds shared operators before loading the non-MetalPort controls. Timing begins after model placement, one checked forward and two warmups. Every sample synchronizes the original MPS backend. The separate calibration series includes forward hooks in the first-pass measurement. The score script checks inputs, tensor placement, finite outputs, CPU comparisons and all three timing rounds. It refreshes the JSON in [evidence/round19](../../evidence/round19/cli.json). Run in a disposable checkout to keep existing records. The regression suite also requires the caches and reference outputs from all preceding rounds.
