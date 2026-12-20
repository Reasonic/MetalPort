# Video and image inference through ONNX

MetalPort ran ten pretrained torchvision exports on one Apple M5 with implicit MPS fallback disabled. Initially only one graph ran. The changes add checked convolution and pooling for video, inference batch normalization, bilinear resizing, constant padding across multiple dimensions and read-only tables.

The input is an opset 17 ONNX graph. U12 remains blocked for serialized TensorRT engines and proprietary plugins. The test uses the torchvision model's primary segmentation output and omits auxiliary training outputs.

| Models | Input per example | Decision |
| --- | --- | --- |
| R3D-18, MC3-18, R(2+1)D-18, Swin3D-T | 3 × 8 × 112 × 112 | One of 400 classes |
| S3D | 3 × 16 × 224 × 224 | One of 400 classes |
| GoogLeNet, DenseNet-121 | 3 × 160 × 160 | One of 1,000 classes |
| LRASPP MobileNetV3-Large, DeepLabV3 MobileNetV3-Large, FCN ResNet-50 | 3 × 160 × 160 | One of 21 classes per pixel |

Each model ran 128 batches alternating sizes one and two per build. Both builds used the same weights, exported bytes and random seeds. Across 2,560 batches and 3,840 examples all 2,688 classifier predictions and 29,491,200 pixel classes agreed with both CPU references. These counts include replays of the same examples across builds. The inputs are seeded Gaussian tensors. This measures implementation agreement and says nothing about accuracy on natural images or video.

| Comparison | Largest relative L2 error per batch |
| --- | ---: |
| MetalPort versus ONNX Runtime CPU | 2.398 × 10⁻⁶ |
| MetalPort versus PyTorch CPU | 3.867 × 10⁻⁶ |
| ONNX Runtime CPU versus PyTorch CPU | 3.873 × 10⁻⁶ |

The maximum errors are rounded up. Each batch divided the L2 norm of the difference by the reference norm with a floor of 10⁻³⁰. The runner requires error below 10⁻⁴, identical classifier predictions and pixel disagreement at most 0.1%. The archived result also passed a stricter audit requiring zero disagreements. The runner checks that the input is unchanged and the result resides on MPS.

## Reproduce

The [archive](../../evidence/field/interchange-video.json.gz) contains hashes, versions and per-batch results. Check the recorded comparisons and inventory without a GPU using Python 3.

```sh
python -m benchmarks.field.verify_interchange_video evidence/field/interchange-video.json.gz
```

To regenerate, place each torchvision default checkpoint in a local cache under the filename from its weights URL. The [model list](vision_models.py) pins all ten SHA-256 digests. Install ONNX, ONNX Runtime 1.23.2 and matching PyTorch and torchvision builds. Export once with PyTorch 2.9.1 and torchvision 0.24.1. Use those same files for both replays. The second build used PyTorch 2.14.0 and torchvision 0.29.2. Both ran on macOS 26.6.2.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
mkdir -p results
python -m benchmarks.field.interchange_video cache results --export
python -m benchmarks.field.interchange_video cache results --count 128
```

Use a separate output directory per build. The original experiment ran the same commands with one model name at a time to bound peak memory. Weights and exported graphs are excluded from the repository.
