# MetalPort v0.22 on an Apple M5

**MetalPort ran six CUDA-dependent configurations unchanged.** The two other adapters stopped at load time on all six. On workloads all three could run, the choice of attention implementation mattered more than the choice of adapter.

[Raw measurements](../../evidence/transfer/comparison.json) · [Model checks](../transfer/README.md) · [Full performance report](../../PERFORMANCE.md)

## What ran unchanged?

We used the [six pinned model cases](../transfer/README.md) from the development suite. We selected them for challenging dependencies and used them to improve MetalPort. Four are reduced configurations with initialized weights. Pythia and SmolLM use pretrained checkpoints.

| Project | MetalPort with compiler | [mpsify](https://github.com/rgabhi2526/mpsify/tree/3514a37cbecaf533e663fd4926306c1afc80ebc5) | [TorchDevice](https://github.com/unixwzrd/TorchDevice/tree/8314b79d78822817e3db2931bdd035d1526296cc) |
| --- | --- | --- | --- |
| RWKV v4, SSN | Both ran | CUDA build tools required | CUDA build tools required |
| GPT Ladder | Ran with local Triton worker | Missing Triton | Missing Triton |
| Neighborhood Attention Transformer | Ran with CuPy adapter | Missing CuPy | Missing CuPy |
| Pythia, SmolLM | Both ran with compiled attention | Missing FlashAttention 2 | Missing FlashAttention 2 |

This counts completed forward passes. We reused [MetalPort's verified runs](../../evidence/transfer/results.json) at the same runtime digest and replayed the dependencies in isolated processes with each competitor. MetalPort also completed both pretrained cases at the requested lower precision, but needed `--transformers-fp32` for all 190 top token choices to match the FP32 CPU. These models can run without FlashAttention if the caller selects a portable backend.

## How fast was shared work?

Times below are milliseconds per synchronized forward. Lower is better. We tested on a MacBook with a 10-core M5 GPU, 32 GB of unified memory, PyTorch 2.9.1, Python 3.13.9 and automatic CPU fallback disabled. Model loading, placement and file I/O are outside the timers.

| FP32 workload | Native MPS | MetalPort dynamic | mpsify | TorchDevice | MetalPort compiled attention |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pythia-70M, 69 input tokens | 6.992 | 7.441 | 7.039 | 7.346 | **6.171** |
| SmolLM-135M, 83 input tokens | 18.089 | 18.303 | **18.074** | 18.543 | 18.170 |
| YOLOv8n, first pass | 23.67 | 23.53 | **22.96** | 23.37 | — |
| YOLOv8n, repeated pass | **8.39** | 8.95 | 8.55 | 8.84 | — |

**Pythia** took 12.3% less time with compiled attention than with mpsify and 16.0% less than with TorchDevice. With the same standard attention as the other runtimes, MetalPort dynamic took 6.4% longer than native PyTorch. **SmolLM** was within 0.6% of mpsify with compiled attention. **YOLOv8n** took 4.7% longer on the repeated pass with MetalPort than with mpsify. Small differences can change with system load.

For the first four columns we loaded the same portable Transformers 4.57.3 model on CPU before activating each adapter. All used PyTorch scaled dot-product attention. The last column used the original FlashAttention request with MetalPort's FP32 option. All standard paths gave byte-identical logits. Compiled logits differed numerically, with the same top choices at all 152 positions in the two timed inputs. Each trial used five warmups and 21 timed calls on one fixed input without a KV cache. We report the median of three process medians. These are full input passes, not autoregressive generation rates.

For detection we loaded YOLOv8n on CPU, activated the adapter, placed the model and image tensors using CUDA calls or native MPS, then ran the fused Ultralytics PyTorch backend. We timed one pass over all 128 images after one square warmup, then repeated the pass in the same process. Each value is the median of three fresh process means. Rectangular batching used 20 actual input shapes. First encounters with new shapes were often slow. Every pass across all four runtimes produced the same hash of pre-NMS predictions. We did not time preprocessing, non-maximum suppression, output readback or scoring.

## Which NVIDIA card is closest?

**There is no single NVIDIA equivalent.** The closest published time varies by workload. These are separate studies, with no CUDA device attached to this Mac.

| Workload | M5 result | Public NVIDIA result | Interpretation |
| --- | ---: | ---: | --- |
| [YOLOv8n](detect.py), PyTorch FP32, COCO128, nominal size 640, batch one | 23.53 ms/image first pass, 8.95 ms repeated | [RTX 2060, 17.69 ms/image](https://community.ultralytics.com/t/unofficial-benchmark-results-how-fast-can-you-yolo/59) | The M5 took 33% longer on the comparable first pass. The NVIDIA post has no matching repeat. |
| [BasicVSR++](../../PERFORMANCE.md#basicvsr-on-m5-and-nvidia), REDS4, 4× to 720p | 97.20 ms/frame | [RTX 4090, 98 ms/frame, Table 3](https://arxiv.org/pdf/2512.23709v3#page=11) | The specialized M5 runner was within 1% of this published time. Precision and implementation differ. |
| [SDXL Turbo](../../PERFORMANCE.md#sdxl-turbo), one step, 512 × 512 | 1.046 s/image | [RTX 4090, 10 images in about 2 s](https://pc.watch.impress.co.jp/docs/column/nishikawa/1553519.html) | About 5× higher reported NVIDIA throughput. The Mac used Diffusers and the PC used AUTOMATIC1111. |
| [FastWan](../../PERFORMANCE.md#matched-fastwan-and-fastmetal-qad-video), three steps, 81 frames at 832 × 480 | 88.46 s | [RTX 4090 about 3.4 s, RTX 5090 about 1.78 s](https://huggingface.co/FastVideo/FastWan-QAD-FP8-1.3B) | Different distilled checkpoints, precision, attention and timing boundaries. The Mac includes loading and video export. |

The YOLO comparison follows the RTX 2060 post's Ultralytics 8.2.48 settings, including the [batch-one validation call](https://github.com/ultralytics/ultralytics/blob/v8.2.48/ultralytics/utils/benchmarks.py#L136-L138). The public run used PyTorch 2.2.0 and CUDA 12.1. Our test reproduces the inference portion only. The same thread reports 19.56 ms for an RTX 4090 on another system, illustrating how host overhead and software affect small batches. Neither number gives a reliable general GPU ranking.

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
