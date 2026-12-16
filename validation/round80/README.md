# Wan spatial resolution check

Use [round 70](../round70/README.md) assets, model digests, CPU UMT5 embeddings and the same seed. The denoiser uses the round 78 runtime. The subsequent CUDA parser changes have no role in this Diffusers pipeline. Run on an idle M5 and keep the two stages in separate processes. The earlier combined run at smaller resolution exceeded 30 GB system swap. The 80% and 70% limits apply to PyTorch MPS allocations, not system-wide pressure.

```sh
set -e
mkdir -p outputs/round80 evidence/round80
export PYTHONPATH=.:.cache/round70/lib:.cache/t2v-env PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -B validation/round70/video.py source 704x1280x17x20 5-5
python -B validation/round80/preview.py
```

The preview decodes only the initial causal frame through the original FP32 VAE without tiling. Compare its SHA-256 to [the visual review](review.json) and run `python -B validation/round80/score.py` with the round 79 runtime saved to .cache/round80/before/metalport. A preview cannot establish temporal quality.
