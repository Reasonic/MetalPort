# MetalPort v0.22 on an Apple M5

We timed native PyTorch MPS, MetalPort, mpsify and TorchDevice on the same M5. Each row uses the same model, inputs, precision and timing window across all four paths. We verified identical output hashes before comparing times.

[Raw measurements](../../evidence/transfer/comparison.json) · [Model checks](../transfer/README.md) · [Full performance report](../../PERFORMANCE.md)

## Matched inference timings

Times below are milliseconds per synchronized forward. Lower is better. We tested on a MacBook with a 10-core M5 GPU, 32 GB of unified memory, PyTorch 2.9.1, Python 3.13.9 and automatic CPU fallback disabled. Model loading, placement and file I/O are outside the timers.

| FP32 workload | Native MPS | MetalPort dynamic | [mpsify](https://github.com/rgabhi2526/mpsify/tree/3514a37cbecaf533e663fd4926306c1afc80ebc5) | [TorchDevice](https://github.com/unixwzrd/TorchDevice/tree/8314b79d78822817e3db2931bdd035d1526296cc) |
| --- | ---: | ---: | ---: | ---: |
| Pythia-70M, 69 input tokens | 6.992 | 7.441 | 7.039 | 7.346 |
| SmolLM-135M, 83 input tokens | 18.089 | 18.303 | 18.074 | 18.543 |
| YOLOv8n, first pass | 23.67 | 23.53 | 22.96 | 23.37 |
| YOLOv8n, repeated pass | 8.39 | 8.95 | 8.55 | 8.84 |

For Pythia and SmolLM, we loaded the same portable Transformers 4.57.3 model on CPU before activating each adapter. All four paths used PyTorch scaled dot-product attention and produced byte-identical logits. Each trial used five warmups and 21 timed calls on one fixed input without a KV cache. We report the median of three process medians. These are full input passes, not autoregressive generation rates.

For detection we loaded YOLOv8n on CPU, activated the adapter, placed the model and image tensors using CUDA calls or native MPS, then ran the fused Ultralytics PyTorch backend. We timed one pass over all 128 images after one square warmup, then repeated the pass in the same process. Each value is the median of three fresh process means. Rectangular batching used 20 actual input shapes. First encounters with new shapes were often slow. Every pass across all four runtimes produced the same hash of pre-NMS predictions. We did not time preprocessing, non-maximum suppression, output readback or scoring.

## Reproduce

Use the [transfer setup and pinned downloads](../transfer/README.md#reproduce), a v0.22 wheel or this checkout, and a fresh output directory. The comparison scripts import third-party packages. Review them and their licenses before running. No third-party code, weights or validation images are redistributed.

```sh
mkdir -p .cache/compare .cache/v022/yolo outputs/v022/compare
git clone https://github.com/rgabhi2526/mpsify.git .cache/compare/mpsify
git -C .cache/compare/mpsify checkout --detach 3514a37cbecaf533e663fd4926306c1afc80ebc5
git clone https://github.com/unixwzrd/TorchDevice.git .cache/compare/TorchDevice
git -C .cache/compare/TorchDevice checkout --detach 8314b79d78822817e3db2931bdd035d1526296cc
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 MPSIFY_QUIET=1 PYTHONPATH="$PWD"
for adapter in mpsify TorchDevice; do
  for model in rwkv ladder ssn nat pythia smollm; do
    python -B benchmarks/comparison/run.py "$model" "$adapter" support
  done
done
for trial in 1 2 3; do
  case "$trial" in
    1) adapters="native metalport mpsify TorchDevice compiled" ;;
    2) adapters="compiled TorchDevice mpsify metalport native" ;;
    3) adapters="mpsify compiled native TorchDevice metalport" ;;
  esac
  models="pythia smollm"
  if [ "$trial" = 2 ]; then models="smollm pythia"; fi
  for adapter in $adapters; do
    for model in $models; do
      python -B benchmarks/comparison/run.py "$model" "$adapter" "$trial"
    done
  done
done
```

Run the loops in Bash. For the detector, install the remaining image and plotting dependencies and keep the older Ultralytics package isolated.

```sh
python -m pip install opencv-python matplotlib pandas seaborn psutil
python -m pip install --no-deps --target .cache/v022/yolo/deps ultralytics==8.2.48 py-cpuinfo==9.0.0 ultralytics-thop==2.0.18
curl -fsSL https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt -o .cache/v022/yolo/yolov8n.pt
curl -fsSL https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip -o .cache/v022/yolo/coco128.zip
for trial in a b c; do
  case "$trial" in
    a) adapters="native metalport mpsify TorchDevice" ;;
    b) adapters="TorchDevice mpsify metalport native" ;;
    c) adapters="mpsify native TorchDevice metalport" ;;
  esac
  for adapter in $adapters; do
    python -B benchmarks/comparison/detect.py "$adapter" "$trial"
  done
done
```

The [report builder](report.py) checks the exported timings and hashes. It expects the [compiler benchmark](../compatibility/README.md) output with `--seed 22016` in `outputs/v022/compatibility.json` and the full verbose wheel test log in `outputs/v022/tests.log`. Use the v0.22 runtime to match the recorded transfer results.
