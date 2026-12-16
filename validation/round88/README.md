# Bounded HunyuanVideo 1.5 transformer inference

[Evidence](../../evidence/round88/results.json) · [Streaming harness](measure.py) · [Source entry point](backend.py)

Use the [round 87](../round87/README.md) environment and unchanged runtime. This downloads only the 5.09 GB transformer from the pinned public checkpoint. The reader checks byte count and the full LFS SHA-256 digest, then checks all destination parameter names and shapes against a model constructed on the meta device. Keep weights and raw logs local.

```sh
set -e
mkdir -p outputs/round88 evidence/round88 .cache/round88
curl -fLsS --retry 2 --max-time 900 --max-filesize 5090407648 --continue-at - -o .cache/round88/transformer.gguf https://huggingface.co/jayn7/HunyuanVideo-1.5_T2V_480p-GGUF/resolve/6aac325460d2f2cfe49ad8fb71f5ed2e4f1c5e24/480p/hunyuanvideo1.5_480p_t2v-Q4_K_M.gguf
export PYTHONPATH=.:.cache/round60/lib:.cache/round84/lib:.cache/t2v-env
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TORCHDEVICE_LOG_LEVEL=ERROR
for mode in native source dynamic mpsify TorchDevice; do
    python -B validation/round88/measure.py "$mode"
done
python -B validation/round88/score.py
```

This is one diffusion prediction at timestep 850, with a seeded synthetic 2 × 8 × 8 video latent and two synthetic text streams (17 and 11 tokens, including padding). The test uses five zero image tokens. It exercises the actual pretrained Diffusers transformer, including input projection, token refinement, 54 dual-stream blocks and the output projection. It does not exercise tokenizer, prompt encoder, scheduler, VAE or video quality. This reduced sequence length cannot predict a full-resolution generation time.

The model-specific loader is a validation harness. It splits fused QKV entries and swaps the two halves of the final adaptive normalization tensors. It casts the input projection to FP16 and unpacks each block on MPS. The initial pass records both stream hashes after every block. The final text stream repeats the previous text hash in the native control. Only the video output is used by the final projection. All subsequent passes compare the final output hash. Driver and live tensor memory are sampled after each block, so temporary spikes between samples can be higher. A guard stops the run if sampled driver memory reaches 8 GiB.

Setup includes the checkpoint digest, model construction, import and load of weights outside the 54 blocks. Warm forward times include per-block file reads, transfer, unpack, strict assignment, execution, synchronization and release. These measurements include the effects of the filesystem cache. The comparison concerns this specific streaming workflow. Weights held persistently on device would have a different cost.

An initial experiment used Module.to_empty to return blocks to the meta device. TorchDevice kept physical storage and the first run hit the driver-memory guard. A second run with logging reduced confirmed that the parameters were still materialized. All five reported paths instead restore the original meta state dictionaries with strict assignment and verify every parameter was released. The measured timings exclude the failed attempts.
