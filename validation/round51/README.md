# Wan 2.2 TI2V 5B text path

Use the [pinned upstream pipeline components](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/b8fff7315c768468a5333511427288870b2e9635) and the project's separate FP16 UMT5-XXL encoder. The encoder file in `.cache/wan/text_encoder/model.safetensors` comes from [Comfy-Org](https://huggingface.co/Comfy-Org/Wan-2.1/tree/d6258323e18f14c60d37899da97ca555f3118259). Use the [Wan 2.1 tokenizer and encoder config](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b) with wan_video.encode. Use PyTorch 2.9.1, Diffusers 0.35.2, Transformers 4.57.3, Accelerate 1.11 and the [comparison checkouts](../../evidence/round15/competitors.json) in separate processes.

From the project root with the round 50 runtime copied to .cache/round51/before/metalport and .cache/round52/before/metalport and its passing suite log retained, run

```sh
mkdir -p outputs/round51
cp outputs/round50/tests.log outputs/round51/tests.log
export PYTHONPATH=.cache/round52/before:.:.cache/t2v-env PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -B validation/round51/fetch.py
python -B validation/round51/encode.py
for mode in native source dynamic mpsify TorchDevice
do
    python -B validation/round51/video.py "$mode" small > "outputs/round51/small-$mode.log" 2>&1 || exit 1
done
python -B validation/round51/video.py source clip
python -B validation/round51/video.py source wide
python -B validation/round51/video.py dynamic lake
python -B validation/round51/decoder.py
python -B validation/round51/score.py
```

Fetch checks sizes and Git blob SHA1 or LFS SHA256. Model files stay local. The encoder exits before generation. The unchanged Diffusers WanPipeline gets shared prompt embeddings, seeded CPU noise and the upstream scheduler. Only the deployment caller requests CUDA. The BF16 transformer and FP32 VAE parameters are checked on MPS. Diffusers ignores the VAE config field clip_output=false in this version. The pipeline clamps decoded values before returning frames. Comparisons apply to this pinned pipeline only.

Timings include synchronized denoising, decoding and postprocessing. They exclude input cloning, setup, output copies and MP4 encoding. Live bytes are samples after inference. Only the first frame tensor batch is saved per process after checking repeat equality. Each guided example has one run and separate settings. The decoder probe compares one seeded latent independently on CPU and MPS. Inspect generated clips visually because finite, moving output alone can still contain severe artifacts. The 258-test log is inherited from round 50 with identical runtime hashes.
