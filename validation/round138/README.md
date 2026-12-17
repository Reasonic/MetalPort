# Running pretrained InternImage-T on the M5

The [published build](https://github.com/Reasonic/MetalPort/commit/9e4eadb47104fb24e8887e591b6577c84b5ddd81) stopped at `import DCNv3`. With the new compiler, the original classifier ran **all 30 deformable convolution blocks** and reproduced the reference's top five classes on the [PyTorch dog photo](https://github.com/pytorch/hub/blob/c3beaae7d32fca2a23fec30aa7938ef5c9b6e5d5/images/dog.jpg). The largest absolute difference across all 1,000 logits was **0.00000149**.

[Previous wheel](../../evidence/round138/before.json) · [New results](../../evidence/round138/results.json) · [Sources and SHA-256 digests](inputs.json) · [M5 benchmark](../../evidence/round138/m5.md)

## Classifier

The [test](classifier.py) loads the [original model](https://github.com/OpenGVLab/InternImage/blob/31c962dc6c1ceb23e580772f7daaa6944694fbe6/classification/models/intern_image.py), its T configuration and the [official checkpoint](https://huggingface.co/OpenGVLab/internimage_t_1k_224/tree/5bbdaf823e44c821d6ab663dd8474ce1874ad85a). It removes the checkpoint wrapper's `model.` prefix, then loads all 29,918,424 parameters strictly. The input is a 224 × 224 crop. The control substitutes the upstream CPU PyTorch implementation only for DCNv3 and keeps the rest of the model on MPS.

| Installation on a 10-core M5, 32 GB | Dynamic placement | Source placement |
| --- | ---: | ---: |
| Checkout | 44.83 ms | 41.14 ms |
| Wheel | 45.18 ms | 41.82 ms |

Each cell is the median of three synchronized warm forwards with batch size one. Loading, preprocessing and the reference pass are outside the timer. Every repeat matched the first output exactly. The four runs also produced the same logit digest. The top five class indices were 258, 259, 261, 152 and 270. One image checks numerical transfer. It cannot establish dataset accuracy or a speedup over CUDA.

## Extension coverage

**Eight extension imports across seven repositories** failed on the previous wheel. All eight now load and run in both placement modes from the checkout and wheel, using the same pinned upstream files. They represent **four operator families**. Five of the projects share closely related deformable attention code. MOTR and DAB-DETR were added after the first working implementation and passed before the subsequent FlowNet2 changes. Other failures informed development, so this is a regression set.

| Upstream project | What ran | Largest absolute FP32 error |
| --- | --- | ---: |
| InternImage | DCNv3 forward, three gradients and module | 0.00000716 |
| Deformable DETR | Multi-scale attention, three gradients, layer and encoder-decoder | 0.00000763 |
| DINO, Mask2Former, MOTR, DAB-DETR | Each project's attention forward, three gradients and layer | 0.00000763 |
| NVIDIA FlowNet2 | Channel normalization and input gradient | 0.00000048 |
| NVIDIA FlowNet2 | Bilinear and nearest resampling, bilinear image and displacement gradients | 0.00000430 |

The [deformable operator tests](deform.py) exercise four FP32 shapes per integration, two spatial scales for attention, single and multiple batch chunks, and 4, 7, 8 and 32 channels per group. A fifth DCNv3 case uses FP16 with the center removed. Its forward result matched the rounded control exactly and the largest gradient difference was 0.0009765625. The harness rejects nonpositive chunk sizes. The transformer uses two encoder and two decoder layers, seeded weights, two feature levels and a padding mask.

The [FlowNet2 tests](flow.py) use the original Python classes and both `.cc` host bindings, with input shapes 1 × 2 × 7 × 9 and 2 × 4 × 11 × 13. The controls use the CPU vector norm and border-padded grid sampling with a one-pixel kernel. Nearest sampling matched exactly. Each gradient check calls the upstream backward export under inference mode and compares against CPU autograd. Training through the translated wrapper and complete detection, tracking, segmentation or optical flow pipelines remain unverified.

### What changed in U03 and U01

- The build reader follows local helpers that return lists of extensions, resolves bounded source globs, and selects supported CUDA branches without running the build script. It recognizes guarded imports, local version metadata, `.cc` host units and paired architecture flags. A legacy torchvision version check now compares major and minor numbers.
- The host interpreter handles batch loops with a combined limit of 1,024 iterations, outer selections, checked pointer offsets, dtype conversions and views of initialized buffers. The launch path carries four signed size or stride values in read-only metadata. Tests reject invalid displacements, forged streams, unsafe macros and linked files.
- The device compiler supports checked 32-bit views of dynamic shared storage, FP16 widening, and boolean launch arguments. The source still passes through Clang and the restricted Metal backend. MetalPort does not execute arbitrary C++ or build scripts.

The installed wheel also passed the [previous round](../round137/README.md#reproduce) in dynamic placement for the 11 extension modules, all 54 Pointcept launches and the RAFT forward and backward checks. See `wheel.round137_dynamic` in the [recorded results](../../evidence/round138/results.json).

**U03 remains partial.** These cases exercise source builds with available bindings and supported device operations. A build that generates source by running another program, links an external CUDA library or depends on opaque host objects still needs additional compiler support. The earlier [RAFT edge tile](../round137/README.md) remains rejected for an uninitialized shared read.

## Other software items

- **U02** · Liger's tiled SwiGLU and tanh GeGLU kernels ran at widths 47 and 97 with six padded columns. The tiled kernel already worked. The compiler now preserves a Triton tanh import and translates the specific FP32 reciprocal instruction emitted by this toolchain. The largest error was below 0.0000005. [Kernel tests](kernels.py)
- **U04** · AdaCoF's legacy CuPy source compiler and class-style current stream now work with checked tensor owners. The original 21,843,427-parameter model interpolated two seeded 57 × 73 frames through both adaptive filters. The maximum difference from a CPU sampling control was 0.00000018. The network used seeded weights. Standalone checks also exercise negative offsets and two dilations.
- **U07** · Gemma 2 requires the score cap before the additive attention bias. Applying it afterward made masked keys visible. The [decoder checks](models.py) compare seeded, two-layer Gemma 2 and Gemma 3 models to eager MPS across a 37-token prefix, five cached tokens and one decode token, with left padding. All **164 of 164** top choices agreed. Gemma 3 was already passing and did not request softcapping. These are small configurations.

## Reproduce

Use a trusted checkout with Clang, MPS and an [external Triton worker](../round121/README.md). The tested worker used Triton 3.5.1 in an offline Linux container. The [fetch step](fetch.py) checks the pinned digests. The following commands run upstream Python code. No upstream build script is executed.

```sh
python -m pip install 'torch==2.9.1' 'torchvision==0.24.1' 'transformers==4.57.3' 'timm==0.9.16' 'setuptools<81' pyyaml safetensors '.[compiler,cuda-source]'
python -m validation.round138.fetch
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
for mode in dynamic source; do
  python -m validation.round138.classifier "$mode"
  for project in InternImage Deformable-DETR DINO Mask2Former MOTR DAB-DETR; do
    python -m validation.round138.deform "$project" "$mode"
  done
  for op in channelnorm resample2d; do
    python -m validation.round138.flow "$mode" "$op"
  done
done
python -m validation.round138.kernels AdaCoF
for op in _geglu_tanh_forward_kernel _swiglu_forward_kernel_tiled; do
  python -m validation.round138.kernels "$op" /path/to/triton-worker
done
python -m validation.round138.models models.json
python -m unittest discover -s tests
python benchmarks/compatibility/run.py compatibility.json --seed 138033
python -m validation.round138.verify
```

The last command verifies the saved evidence offline. The [compiler suite](../../evidence/round138/compatibility.json) and [regression tests](../../evidence/round138/validation.json) are separate from the new integrations. The [Qwen check](../../evidence/round138/generate.json) compares all 32 generated tokens and a logit digest with the previous build.
