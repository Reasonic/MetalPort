# Wan scheduler comparison

Use the [round 70](../round70/README.md) weights and independently encoded prompts. Save the unchanged round 81 runtime at .cache/round82/before/metalport and retain the suite logs. The control is the [round 75](../round75/README.md) guidance 5 preview of the original UniPC latent. Keep the two GPU stages separate.

```sh
set -e
mkdir -p outputs/round82 evidence/round82
export PYTHONPATH=.:.cache/round70/lib:.cache/t2v-env PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -B validation/round82/video.py source 384x640x17x20 5-5
python -B validation/round82/preview.py
python -B validation/round82/decode.py 384x640x17x20-5-5-source mps
for mode in native dynamic; do
    python -B validation/round82/video.py "$mode" 384x640x17x20 5-5
    cmp "outputs/round82/384x640x17x20-5-5-$mode.npy" outputs/round82/384x640x17x20-5-5-source.npy
done
(
cd outputs/round82
ffmpeg -n -framerate 16 -start_number 0 -i '384x640x17x20-5-5-source-mps-%d.png' -frames:v 17 -c:v libx264 -threads 1 -crf 13 -pix_fmt yuv420p -movflags +faststart Wan22-Sailboat.mp4
ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=codec_name,width,height,r_frame_rate,duration,nb_read_frames -of json Wan22-Sailboat.mp4 > stream.json
)
python -B validation/round82/score.py
```

The harness supplies the upstream FlowMatchEulerDiscreteScheduler with shift 5 and 1,000 training timesteps. The solver and its default time grid change together. The model, seed, 20 inference steps, prompt, guidance and output dimensions stay fixed. The first causal frame was checked separately, followed by one full decode of the shared latent. The encoder used 16 fps for a short review copy. Check the [reviewed frame indices](review.json) before scoring. Only mark this path complete if the saved latent bytes, decoded array digest and visual review agree. [Evidence](../../evidence/round82/results.json)
