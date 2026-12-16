# Local validation after MetalPort v0.14

The [report](../../../PERFORMANCE.md#four-additional-projects-on-the-m5) covers the tests. These scripts measure intermediate builds leading to v0.15. The third-party repositories, weights, audio and images stay outside the package. Check the terms of each upstream project before reuse.

## Inputs

The asset directory is `.cache/round15`. [lock.json](lock.json) records GitHub revisions, archive digests, individual Python files, checkpoints and the tested v0.14 wheel. Each repository is a GitHub codeload tarball at the specified revision. Extract using the data-only tar filter. Keep its contents in the folders below, alongside each same-named .tgz and GitHub commit .json. The setup script expects the original MetalPort speech fixture pinned in [ports.lock.json](../../../ports.lock.json).

- `Zero-DCE` uses its packaged Epoch99 model and the first three sorted images from each of DICM and LIME. The CLI sees just those six input files.
- `melgan` uses [epoch 6400](https://github.com/seungwonpark/melgan/releases/download/v0.3-alpha/nvidia_tacotron2_LJ11_epoch6400.pt) as melgan.pt and the repository's default YAML via the official config argument. The checkpoint has no embedded config. The inputs are 80-channel log mel features of the first two seconds of each of two LibriSpeech clips. FFmpeg resamples to 22,050 Hz before feature extraction.
- `RVM` uses [MobileNetV3](https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3.pth) as rvm.pth. Take 12 consecutive frames from the project's showreel GIF. Use PIMS 0.7 and slicerator 1.1.0 in the isolated deps folder. The PNG-sequence path avoids video codec differences.
- `Pytorch_Retinaface` uses its own curve/test.jpg and the [pinned mirror](https://huggingface.co/nutPace/openface_weights/tree/3844412b54706ed0a930b99589508ed3c101f39e) for weights/mobilenetV1X0.25_pretrain.tar and weights/Alignment_RetinaFace.pth. Both hashes matched the mirror's LFS digests. All 300 detector keys loaded. No independent hash from the original authors was available.

## Replay

Run these files from the MetalPort root with the existing Python environment. The commands use local assets and separate subprocesses. Use a new output directory for a fresh trial. The harness skips completed status files, including recorded failures. Keep the published wheel and previous outputs for comparison.

```sh
python -B experiments/next/round15/setup.py
python -B experiments/next/round15/run.py release cpu
python -B experiments/next/round15/run.py release gpu
python -B experiments/next/round15/run.py final gpu
python -B experiments/next/round15/score.py
python -B experiments/next/round15/resident.py
python -B experiments/next/round15/regress.py
```

[run.py](run.py) runs the original entry points in disposable copies, forces weights-only loads and disables implicit MPS fallback. It records actual convolution placement or the frozen TorchScript graph's tensor constants, inputs, recurrent state and outputs. [score.py](score.py) compares application outputs and runs the same CPU postprocessing on both sets of raw RetinaFace predictions for coordinate comparisons. [resident.py](resident.py) directly times the loaded original networks after placement with MetalPort. [regress.py](regress.py) requires the previous nine-project fixtures. It compares hashes against the earlier local experiments in both placement modes. Timings, quality checks and regression hashes are stored under [evidence/round15](../../../evidence/round15/validation.json).

## Compare runtimes

Use the codeload archives for [mpsify](https://github.com/rgabhi2526/mpsify/tree/3514a37cbecaf533e663fd4926306c1afc80ebc5) and [TorchDevice](https://github.com/unixwzrd/TorchDevice/tree/8314b79d78822817e3db2931bdd035d1526296cc). Place each under `.cache/compare` as `<name>.tgz` with its Python package extracted under `<name>/<name>`. Verify archive digests against [the saved comparison](../../../evidence/round15/competitors.json). Each worker imports only the selected runtime. Preserve the validation outputs from the previous section.

```sh
python -B experiments/next/round15/run.py competitors others
python -B experiments/next/round15/run.py defaults others
python -B experiments/next/round15/compete.py
python -B experiments/next/round15/compete.py extra
python -B experiments/next/round15/compare.py
```

The first command tests the unmodified scripts under both shims with implicit fallback disabled and runs the native MPS matting control. The second imports each shim before PyTorch with the fallback variable unset. Both force weights-only loading. The resident comparison loads checkpoints with CPU mapping, then requests CUDA under each shim and MPS under the native control. Source placement uses the same placement helper as transformed CUDA calls. Keep the runtime active throughout each timed forward. The harness tests layer and output placement and compares first and last outputs in each process.

The extra batch reruns RetinaFace using a CPU mean from NumPy for every runtime. The original benchmark's implicit factory placement mixed CPU and MPS under TorchDevice. The batch also tests matting in eager mode for every runtime. Keep eager and frozen results separate. The aggregator validates inputs and output hashes against the corresponding native MPS trial, preserving failed trials. See the [results](../../../PERFORMANCE.md#competitors-on-the-four-new-projects).
