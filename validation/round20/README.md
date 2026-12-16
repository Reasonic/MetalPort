# Replaying the transfer tests

Use an idle Apple silicon Mac. Measurements used Python 3.13.9, torch 2.9.1, torchvision 0.24.1, transformers 4.57.3, safetensors, NumPy, Pillow, OpenCV and matplotlib. Review all upstream code and licenses before running it. Work from the MetalPort root. The [results](../../evidence/round20/results.json) record the source hashes, original baseline, devices and trial details. Only local, trusted inputs are expected.

## Inputs

Place the following in `.cache/round20/`. Use [lock.json](lock.json) to verify the digests. Keep each original archive and extract it in this directory with its top-level folder intact using a data-only tar filter. The harness checks the Python files against the archives and verifies the input images and weights.

* [SPyNet](https://codeload.github.com/sniklaus/pytorch-spynet/tar.gz/ef759f6a5be949e4f44ff7949d2abc6f5b6f03ed) as `pytorch-spynet.tgz` and [Sintel Final](https://content.sniklaus.com/github/pytorch-spynet/network-sintel-final.pytorch) as `torch/hub/checkpoints/spynet-sintel-final`. All three vision cases use the original demo images.
* [Depth Anything V2](https://codeload.github.com/DepthAnything/Depth-Anything-V2/tar.gz/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf) as `Depth-Anything-V2.tgz` and [Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/03876f8651c73a60fe4c2c48294e09fcb6838fcf/depth_anything_v2_vits.pth) as `checkpoints/depth_anything_v2_vits.pth`.
* [DINOv2](https://codeload.github.com/facebookresearch/dinov2/tar.gz/7764ea0f912e53c92e82eb78a2a1631e92725fc8) as `dinov2.tgz` and [ViT-S/14](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) as `checkpoints/dinov2_vits14_pretrain.pth`.
* Download [01-vector-add.py](https://raw.githubusercontent.com/triton-lang/triton/957fe92afcfb25412ac09ffb2a7aed7ae1911f33/python/tutorials/01-vector-add.py), [swiglu.py](https://raw.githubusercontent.com/unslothai/unsloth/877f3bb645531a5b99b03fc5c65f5eb51c498f6f/unsloth/kernels/swiglu.py) and [geglu.py](https://raw.githubusercontent.com/unslothai/unsloth/877f3bb645531a5b99b03fc5c65f5eb51c498f6f/unsloth/kernels/geglu.py) under those names. The harness extracts the original decorated function text plus Triton imports. Vendor driver initialization, training functions and package wrappers are excluded.
* As in the [previous suite](../round19/README.md), keep the pinned [mpsify](https://github.com/rgabhi2526/mpsify/tree/3514a37cbecaf533e663fd4926306c1afc80ebc5) and [TorchDevice](https://github.com/unixwzrd/TorchDevice/tree/8314b79d78822817e3db2931bdd035d1526296cc) codeload archives at `.cache/compare/{mpsify,TorchDevice}.tgz` and extracted roots at `.cache/compare/{mpsify,TorchDevice}/`. The runner verifies their [earlier archive hashes](../../evidence/round15/competitors.json).
* For the optional transfer probe, place [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) under `.cache/ports/qwen` with the seven files listed in the [Qwen record](../../evidence/round20/qwen.json).

## Current build

Run in a clean output directory. Each spec is a tag, list of workloads and list of runtimes separated by colons. Results in `outputs/round20` are preserved, including failed attempts. Tags `r1`, `r2`, `r3` and `width` opt in to optional xFormers routing. `control` and `before` are reserved for the saved pre-change runtime. For a fresh replay of the new code only, use these commands.

```sh
python -B validation/round20/run.py verified:add_kernel,_fg_kernel,_exact_forward_kernel:cpu,source,dynamic
python -B validation/round20/run.py fresh:spy:cpu,source,dynamic,mpsify,TorchDevice
python -B validation/round20/run.py fresh:depth,dino:native,source,dynamic,mpsify,TorchDevice
python -B validation/round20/run.py fresh2:depth,dino:TorchDevice,mpsify,dynamic,source,native fresh3:depth,dino:dynamic,native,source,mpsify,TorchDevice
python -B validation/round20/run.py width:depth,dino:source,dynamic
PYTHONPATH=. HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 python -B validation/round20/qwen.py
```

The model runner checks MPS device and FP32 at convolution and linear boundaries, the model parameters, inputs and outputs, and each attention block. The depth CLI calls `forward` directly, so a temporary Python profile callback observes this call during validation only. The CLI output is checked separately. The CPU depth control uses the recorded preprocessed tensor because the CLI selects MPS itself. The Qwen probe replaces MLP forward methods only during measured test calls and restores them after each forward. Timing array index 0 denotes native PyTorch and index 1 denotes the translated gate.

## Historical scoring

The pinned pre-change tree was a local working copy saved as `before/metalport` under the cache. Its digests are in the results. Keep this distinct from v0.15. To reproduce the exact tag layout with that snapshot and the earlier regression caches present, use the following commands. The final harness prepares DINOv2 tensors before importing any competitor so all receive identical CPU inputs. TorchDevice's earlier harness-only device conflict is excluded from its timed trials.

```sh
python -B validation/round20/run.py control:depth:native,cpu,source,dynamic,mpsify,TorchDevice before:dino:native,source,dynamic,cpu,mpsify before:spy:cpu,source,dynamic,mpsify,TorchDevice
python -B validation/round20/run.py before:add_kernel,_fg_kernel,_exact_forward_kernel:source,mpsify,TorchDevice
python -B validation/round20/run.py r1:depth,dino:source,dynamic r2:depth:TorchDevice,mpsify,dynamic,source,native r2:dino:mpsify,dynamic,source,native r2:spy:dynamic,source
python -B validation/round20/run.py r3:depth:dynamic,native,TorchDevice,source,mpsify r3:dino:dynamic,native,source,mpsify r3:spy:source,dynamic
python -B validation/round20/run.py final:depth,dino,spy:source,dynamic final2:depth:native,dynamic,source final2:dino:source,dynamic final3:depth:source,dynamic,native final3:dino:dynamic,source,TorchDevice
python -B validation/round20/run.py match1:dino:TorchDevice,native match2:dino:mpsify,TorchDevice
python -B validation/round19/run.py aftervector:tiny,tiny2,cuda,splat:source,dynamic
```

The original 44 hashes come from a replay of [regress.py](../round19/regress.py) with `OUT` set to `ROOT/'outputs/round20'`, `after-splat` replaced by `after-vector` and the destination changed to `evidence/round20/regression.json`. Use `python -B validation/round20/score.py` only with the full historical results and current-build `verified` and `width` runs. It checks input and output hashes and writes the aggregate evidence. Wall times include interpreter startup, instrumentation and all forwards. Only the seven synchronized resident samples enter the per-process median. See [PERFORMANCE.md](../../PERFORMANCE.md#spynet-and-attention-transfer) for the interpretation.
