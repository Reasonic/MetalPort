# HunyuanVideo 1.5 text to video on M5

[Results](../../evidence/round89/results.json) · [Runtime](../../metalport/streaming.py) · [Guard tests](../../tests/test_streaming.py) · [Visual review](review.json)

This is a staged run of the original Diffusers 0.37.1 pipeline on an M5 with 32 GB unified memory. Use the [round 88 environment and 5.09 GB GGUF transformer](../round88/README.md) plus the [pinned metadata](../round83/README.md), FFmpeg, ffprobe, safetensors, Pillow and Transformers 4.57.3. For the transfer check use the existing [Qwen checkpoint](../round78/README.md). Save the round 88 runtime at .cache/round89/before/metalport before applying the streaming change. No model source files or weights need edits.

The [fetcher](fetch.py) checks each selected file against its pinned Git blob or LFS digest. It uses about 15.02 GB for the two text encoders, 5.04 GB for the VAE and a small amount for configuration and tokenizers. Keep working space for swap. The measured run released the four temporary text-weight downloads after verifying the saved embeddings and file hashes. The commands below keep them for reuse if there is sufficient disk space.

```sh
set -e
mkdir -p .cache/round89 outputs/round89 evidence/round89
export PYTHONPATH=.:.cache/round60/lib:.cache/round84/lib:.cache/t2v-env
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -B validation/round89/fetch.py config text
python -B validation/round89/encode.py
python -B validation/round89/fetch.py vae
case_id=224x384x17x20
for mode in source dynamic native; do
    python -B validation/round89/video.py "$mode" "$case_id" 89
    cmp "outputs/round89/$case_id-89-source.npy" "outputs/round89/$case_id-89-$mode.npy"
done
python -B validation/round89/decode.py "$case_id-89-source"
sh validation/round89/export.sh
for mode in source dynamic; do
    python -B validation/round89/transfer.py "$mode"
done
```

The source run was decoded before the remaining controls. The paired runs compare each prediction and the full latent file, so all three use the same decode. The frame review and MP4 hashes are specific to the measured output and local FFmpeg version. Review each frame of a new output before attesting a changed digest. The export script refuses to overwrite an existing video.

## What runs

1. [Encode](encode.py) calls the upstream prompt encoder with a goldfish description and a negative prompt. Both fit in 128 tokens after the pipeline's 108-token crop. The Qwen text weights use BF16 on CPU. The pipeline loads ByT5 and supplies masked zeros for prompts without quoted text. No glyph inference is claimed.
2. [Denoise](video.py) checks the transformer digest and all parameter names and shapes. The checkpoint conversion is specific to this validation. The packed blocks stay on MPS. A model-independent loader materializes FP16 parameters for the current block and restores the original meta parameters when the block finishes. The only image and glyph inputs retained are one fully masked placeholder each. The same reduced padding is used on all paths. This does not test numerical equality against the default padded shapes.
3. The original pipeline executes its FlowMatch Euler schedule with shift 5, guidance 6 and 20 steps. The shared seed is 89. The two MetalPort paths transform the project's CUDA placement and Diffusers unpack calls. Native runs the same loader with explicit MPS placement and stock Diffusers unpacking. Timing includes synchronization and copying the small predictions for hashing. Setup is separate.
4. [Decode](decode.py) runs the untiled FP16 VAE on MPS in a fresh process, using the checkpoint scaling factor and HunyuanVideo postprocessor. The [exporter](export.sh) writes 17 H.264 frames at 15 fps. The generated clip is 384 × 224, below the checkpoint's nominal 480p. Duration and image quality cannot be extrapolated to 480p or longer videos.
5. [Transfer](transfer.py) compares four cached Qwen predictions on 24 streamed layers against the same resident pretrained model. File-backed tensors are converted to FP32 one layer at a time. The first sequence is separate from the three warm sequences. Memory samples record live MPS tensor bytes at load boundaries, excluding CPU buffers, file cache and transient peaks.

## Regression checks

```sh
set -e
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round89/tests.log 2>&1
python -m pip wheel . --no-deps --no-build-isolation --no-index -w .cache/round89/package/wheels
python -B -m zipfile -e .cache/round89/package/wheels/metalport-*.whl .cache/round89/unpacked
PYTHONPATH=.cache/round89/unpacked:.cache/wan-mlx:.cache/t2v-env:. python -B -P -c '
import pathlib, metalport, unittest
assert pathlib.Path(metalport.__file__).resolve().parent == pathlib.Path(".cache/round89/unpacked/metalport").resolve()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
' > outputs/round89/wheel-tests.log 2>&1
python -B validation/round89/score.py
```
