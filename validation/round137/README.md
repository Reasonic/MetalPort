# Unedited CUDA extensions on M5

The previous wheel failed to import all 13 tested extension modules. The new build loaded **13 of 13 across seven repositories** using the original package declarations. All 13 ran numerically checked operations on a 10-core M5 with 32 GiB. Three Pointcept classifiers ran end to end. The other vision tests exercised individual operators. No upstream file was edited and no model name was added to the compiler.

[Previous build](../../evidence/round137/before.json) · [Checkout and installed wheel](../../evidence/round137/results.json) · [Pinned inputs](inputs.json) · [Compiler suite](../../evidence/round137/compatibility.json)

The inputs were new to this round except for returning projects and kernels noted below. Several failures informed the implementation. BEVDet was added after the first loader changes and its build declaration compiled on the first attempt. The results measure transfer to these projects. A representative estimate for all CUDA projects would require a separate blind evaluation.

## Pointcept

The [package](https://github.com/Pointcept/Pointcept/tree/77f87abe69bf098ebccf3e9b08400963954af6ac/libs/pointops) maps `pointops` to `functions` and finds C++ and CUDA files by walking its source tree. The import hook resolves this mapping and the missing `pointops._C` module. The compiler links ten C++ and nine CUDA files. Neither a build script nor a native extension runs.

- The [operator test](pointcept.py) checks all **16 exports** on 17, 33 and 79 points. It covers KNN, ball queries, random selection, sampling, grouping, subtraction, aggregation, interpolation and two attention operations. Random queries are checked for valid unique indices and matching distances. The deterministic ball test covers a single hit with padding. It does not certify the oversubscribed sampling branch.
- Six gradient wrappers ran directly under inference mode. Their reference uses CPU autograd. The relation wrapper discards its computed weight gradient, so the harness checks that buffer with an additional direct call. General training remains outside this test.
- The [classifier test](classifier.py) runs unchanged Cls26, Cls38 and Cls50 forwards with 4,096 points and seeded weights. The control replaces only nearest-neighbor search and farthest-point sampling with CPU calculations. The model remains on MPS. All **120 logits** matched exactly in dynamic and source placement. The three forwards launched 8, 12 and 16 compiled kernels respectively. This checks numerical transfer without measuring trained accuracy.

After one initial forward and the control, the harness timed five synchronized forwards in each placement. The table shows medians from the checkout, excluding setup and input preparation. Each measured forward reproduced the first output exactly.

| Classifier | Parameters | Dynamic | Source |
| --- | ---: | ---: | ---: |
| Cls26 | 349,288 | 132.03 ms | 130.61 ms |
| Cls38 | 2,154,000 | 147.61 ms | 145.79 ms |
| Cls50 | 3,262,872 | 160.72 ms | 158.22 ms |

## Other extensions

[Eleven module tests](extensions.py) ran in both placement modes at 17, 67 and 259 input elements or anchors. The harness imports the relevant source subtrees independently of the full applications. Each call must produce an MPS result and record a compiled launch. The CPU references use independent indexing, distance, accumulation or interpolation operations.

| Project | Exercised paths |
| --- | --- |
| BEVDet | Depth-weighted BEV pooling v2 |
| MIT BEVFusion | BEV pool, point gather, ball query, KNN and grouped feature gather |
| MMDetection3D | BEVFusion pooling and DSVT group indices. Atomic order is unspecified, so each group's sorted indices must cover exactly zero through its count minus one. |
| OpenPCDet | ROI point pooling with full, empty and repeated-point boxes. The previously tested PointNet++ batch package now loads automatically for sampling. |
| Sparse4D | Deformable aggregation with two cameras and two feature scales, compared with bilinear grid sampling |

The ROI test exercises three dependent launches and partially written temporary storage. [Negative tests](../../tests/test_extension_packages.py) check rollback, invalid frees, linked directories, stale imports and invalid accessor layouts. The temporary-buffer implementation supports int32 allocations up to 256 MiB cumulatively per call. The validity map and transactional copies need additional memory.

## RAFT

RAFT was a separate operator test in dynamic placement. The [alternate correlation extension](raft.py) imports directly from the original build declaration. Both exports passed on three complete tile shapes with 32 or 64 channels, one or two coordinate maps and radii one or two. The control uses bilinear sampling and CPU feature gradients. The original kernel returns a zero coordinate gradient, which the harness checks separately. These are operator tests.

A three-row input reaches an uninitialized shared coordinate in the last 4 × 8 tile. The test requires rejection before output commit. The checked path covers contiguous FP32 and int32 packed accessors with constant axes. Arbitrary C++ control flow, unsupported host ABI types, external libraries and custom build processes still keep **U03 partial**.

## Triton and CuPy

The [kernel harness](kernels.py) runs three additional Flash Linear Attention functions from the previously pinned activation module. ELU plus one forward and backward use the Triton libdevice import. Sigmoid backward also ran. Each reads 33 valid columns from padded rows and checks the result against CPU PyTorch. The harness supplies the same explicit platform flags as round 136. Four configurations per shape survived the tuning checks.

The Softmax Splatting repository's original CuPy wrappers ran summation splatting and 81-channel correlation on three inputs each. Independent controls use a four-way scatter and an unfolded patch product. The correlation kernel uses a dynamic shared byte array for FP32 tiles. MetalPort adds checked synchronization before tile reuse. The tests do not establish CUDA driver interoperability or parity with NVIDIA hardware.

## Attention

[The decoder test](models.py) uses Transformers 4.57.3 with a 37-token prefix, five cached tokens and a final single token. The second sequence has four left-padding positions. At all 82 nonpadding positions per model the harness compares every logit and checks the top choice against eager MPS. **246 of 246** choices agreed.

| Model | Weights | Attention path | Calls |
| --- | --- | --- | ---: |
| Pythia-31M | Pretrained | Bounded FP32 MPS | 18 |
| SmolLM2-135M | Pretrained | Fused grouped-query attention | 90 |
| Small Mistral | Seeded | Fused grouped-query attention with a 16-token sliding window | 6 |

The previous build also passed both pretrained controls. It rejected Mistral’s sliding-window modifier. These are fixed-input comparisons. Pythia and SmolLM2 serve as attention controls and do not require CUDA to run normally.

## Reproduce

Use a clean checkout on Apple silicon with Clang. Review the [pinned files](inputs.json) and licenses before executing third-party Python. The fetch command checks SHA-256 hashes. The kernel harness needs a trusted local command that runs [triton_export.py](../../metalport/compiler/triton_export.py) with Triton 3.5.1. The study used a network-disabled Linux container for compilation. All kernel execution took place on the Mac.

```sh
python -m pip install 'torch==2.9.1' 'transformers==4.57.3' einops '.[compiler,cuda-source]'
python -m validation.round137.fetch
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
for mode in source dynamic; do
  python -m validation.round137.extensions "extensions-$mode.json" "$mode"
  python -m validation.round137.pointcept "operators-$mode.json" "$mode"
  python -m validation.round137.classifier "classifier-$mode.json" "$mode"
done
python -m validation.round137.raft raft.json
python -m validation.round137.models models.json
python -m validation.round137.kernels kernels.json /path/to/triton-worker
python -m unittest discover -s tests
python benchmarks/compatibility/run.py compatibility.json --seed 137033
python validation/round137/verify.py
```

The last command checks the saved evidence offline. Both builds passed [681 regression tests](../../evidence/round137/validation.json) and the same 400 compiler cases. The [M5 benchmark](../../evidence/round137/m5.md) and [Qwen regression](../../evidence/round137/generate.json) are separate from the transfer checks.
