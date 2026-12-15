# Specialized runners on Apple silicon

These optional Python programs use model-specific loading and inference code alongside MetalPort operators. They are separate from the automatic `metalport run` path. Start each group in a fresh virtual environment at the repository root. The fetch scripts download third-party files and check their hashes. Review the relevant project and model terms before using them.

## FastWan video generation

The [FastWan runner](fastwan_long.py) uses a three-step MLX transformer with dense attention. It processes one head at a time and keeps every key and value. The optional TAEHV decoder trades some reconstruction accuracy for speed.

The Wan base components and FastWan checkpoint require multiple gigabytes of storage. The following example downloads them, adds the [TAEHV decoder](https://github.com/madebyollin/taehv), and generates 81 frames at 832×480.

```sh
python -m pip install -r requirements-ports.txt .
mkdir -p outputs
sh fetch_wan.sh
python fetch_ports.py fastwan
curl -fsSL https://raw.githubusercontent.com/madebyollin/taehv/9055eee0391548d1787938d040a161cbe396bf98/taew2_1.pth -o .cache/ports/taew2_1.pth
python fastwan_long.py --name sailboat --width 832 --height 480 --frames 81 --tiny
python check_fastwan_long.py outputs/sailboat.mp4
```

Use a fresh name for each run. For a 10-second 720p clip, use `--width 1280 --height 720 --frames 160 --fps 16`. To resume an interrupted generation, repeat the same settings with `--resume`. Omit `--tiny` to use the larger decoder. Use `--standard-attention` for the original dense layout.

On a 10-core M5 GPU with 32 GB of unified memory, one 720p run with the small decoder took 22 minutes 38 seconds after imports. [The recorded comparison](evidence/fastwan-720p-10s-head1-dense-check.json) shows the three intermediate tensors matched the previous dense implementation, and the encoded video matched a replay with the same decoder. That result applies to the tested seed and configuration.

## Language, vision and speech

Use `python -m pip install -r requirements-ports.txt .`. Download only the checkpoints needed for your task. The `--run` examples select policies previously measured on the M5. Results may differ on other hardware.

```sh
python fetch_ports.py classify image
python port_models.py classify --run --image .cache/ports/image/cats.png --output outputs/local
python fetch_ports.py qwen
python port_models.py qwen --run --text "What is the capital of Japan?" --output outputs/local
python fetch_ports.py mamba
python mamba_lm.py --run --prompt "A good cup of tea" --tokens 8
python fetch_ports.py tts
python speech_metal.py --run --text "A lighthouse at sunset." --output outputs/local/speech.wav
```

See [the download manifest](ports.lock.json) and [the task runner](port_models.py) for the other supported models.

## Video upscaling

Install FFmpeg and FFprobe on your path. Use a constant-frame-rate SDR input for the [BasicVSR++ upscaler](upscale_video.py).

```sh
python -m pip install '.[vision]' opencv-python
sh fetch_video.sh
python upscale_video.py input.mp4 output.mp4 --device mps
```

## 3D and registration

Install `python -m pip install -r requirements-3d.txt .`. For TripoSR, run `sh fetch_tripo.sh` and see `python reconstruct.py --help`. For FCGF, run `sh fetch_fcgf.sh` and see `python align_clouds.py --help`. The [third-party notices](THIRD_PARTY.md) identify the upstream implementations.
