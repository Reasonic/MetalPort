# Specialized runners on Apple silicon

These optional Python programs use model-specific loading and inference code alongside MetalPort operators. They are separate from the automatic `metalport run` path. Start each group in a fresh virtual environment at the repository root. The fetch scripts download third-party files and check their hashes. Review the relevant project and model terms before using them.

## MiniMax H3 video with sound

The [H3 runner and paired benchmark](benchmarks/h3/README.md) use the same MLX-Serve FL2VA 4-bit pack to generate video and 32 kHz stereo audio. The default trial uses 864×480, 124 frames and four Turbo steps. Check the model license and disk requirements in the guide before downloading.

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

For repeated prompts across seeds, add `--cache-prompt` to each run. A hit skips the text encoder and restores its FP16 output. Each prompt takes about 4 MiB in `.cache/ports/prompt-cache`. Keep this directory private. Embeddings can reveal information about your input. Delete the directory to clear the cache. The local runner’s own JSON also contains your original prompt.

For experiments, `--join-queries` reuses the normalized input across query, key and value projections and groups query tiles before dense attention. This requires head batching and at most 43,690 tokens. It increased peak memory on the M5 and showed no consistent full-video gain, so it stays off by default. A resumed run keeps the original layout.

Version 0.14 automatically combines RMS normalization and rotary encoding for dense FastWan on the tested Apple M5, macOS 26.6.2 and MLX 0.32.5. It checks the device and verifies a small FP16 result first. The path requires the default 8,192 rows and one head per call. The larger decoder also uses the same transformer. Other configurations retain the original projection operations. `--no-fused-rotary` forces the reference. `--fused-rotary` explicitly requires a supported setup. Resuming preserves the original choice, including the reference for older checkpoints.

**Community trials** · Explicit `--fused-rotary` also accepts M4 Pro and M5 Max on macOS 27.3, and M5 Ultra on 27.0, with MLX 0.32.5 and the same dense layout. Each trial requires four bitwise probes. Automatic selection is unchanged. See the [validation matrix and paired 480p instructions](benchmarks/community/REPORTS.md#m5-ultra-and-fastwan-rotary-validation).

To reproduce the [720p comparison](PERFORMANCE.md#v014-fused-normalization-and-rotary-encoding), run the following on an idle GPU with the assets above. The first two commands time the fused path and replay one block in alternating order. The final two commands render the reference and check both outputs. Use fresh names and keep both sets of saved latents.

```sh
python fastwan_long.py --tiny --name fused720 --fused-rotary
python benchmark_fastwan_block.py outputs/block-pairs.json
python fastwan_long.py --tiny --name reference720 --no-fused-rotary
python verify_fastwan_fusion.py reference720 fused720
```

### Replay the comparison with FastMetal-QAD

Use the same local Wan tokenizer, UMT5 weights and TAEHV checkpoint as above. The comparison environment also had `imageio==2.37.2` and `av==16.0.1`. Review [FastVideo at the tested revision](https://github.com/hao-ai-lab/FastVideo/tree/4c41c999980f4597d768342d5be3dd7dcd5d25b9) before executing it. Place its source tree under `.cache/compare/official`. Place `mlx_dit.json` and `mlx_dit.safetensors` from [the INT8 checkpoint](https://huggingface.co/FastVideo/FastMetal-1.3B-QAD/tree/2dac0154b217adabf8895d6cde7d6d93e68b7bec) directly under `.cache/compare`. Verify the files against the [recorded hashes](evidence/performance/fastmetal-paired.json).

The [launcher](run_fastmetal.py) bypasses package initializers that pull in unrelated training and distributed dependencies. It runs the upstream MLX script and its inference modules unchanged. Start each command in a fresh process from the repository root. Set a fresh output name per run and alternate order across pairs. Both runners generate all 81 frames and use the full attention context. Prompt caches are off.

```sh
prompt=$(python -c 'import json; print(json.load(open("evidence/performance/fastwan-480p.json"))["settings"]["prompt"])')
python fastwan_long.py --name mp1 --no-fused-rotary --width 832 --height 480 --frames 81 --fps 16 \
  --seed 108 --prompt "$prompt" --head-chunk 1 --kv-stride 1 --tiny
PYTORCH_ENABLE_MPS_FALLBACK=0 FASTVIDEO_MLX_WINDOW=0 HF_HUB_OFFLINE=1 \
  PYTHONPATH=.cache/compare/official:.cache/wan-mlx:.cache/t2v-env \
  python run_fastmetal.py --model-root .cache/wan --mlx-checkpoint .cache/compare \
  --width 832 --height 480 --num-frames 81 --fps 16 --seed 108 --prompt "$prompt" \
  --num-inference-steps 3 --torch-device mps --no-prompt-cache --no-fast --no-fast-spatial \
  --decode-backend taehv --taehv-checkpoint-path .cache/ports/taew2_1.pth \
  --output-path outputs/qad1.mp4 --metrics-json outputs/qad1.metrics.json
```

Before v0.14, on a 10-core M5 GPU with 32 GB of unified memory, one 720p run with the small decoder took 22 minutes 38 seconds after imports. [The recorded comparison](evidence/fastwan-720p-10s-head1-dense-check.json) shows the three intermediate tensors matched the previous dense implementation, and the encoded video matched a replay with the same decoder. That result applies to the tested seed and configuration.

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
