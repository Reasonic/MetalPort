# Point-cloud models, kernel transfer and attention on M5

MetalPort ran three unmodified [PointMLP](https://github.com/ma-xu/pointMLP-pytorch/tree/1ab7f04e88d2aeb8fd16921a2b2fc4fba950b6df) forwards on an Apple M5 with 10 GPU cores and 32 GB. All **18 exported functions** in two related point-cloud extensions matched CPU controls across three input sizes. Two public language checkpoints and an initialized Doge decoder matched eager MPS on **129 of 129 next-token choices**. These measurements cover the [pinned inputs](inputs.json). They do not establish task accuracy or NVIDIA parity.

[Previous build](../../evidence/round136/before.json) · [Source and installed wheel](../../evidence/round136/results.json) · [400 compatibility cases](../../evidence/round136/compatibility.json) · [Regression checks](../../evidence/round136/validation.json)

## Extension coverage

The previous wheel at `892749b` rejected the PointNet++ JIT options and OpenPCDet's multiline host macros. We used those failures during development. The PointMLP models were selected after both extensions worked. They provide a transfer check of an existing dependency in new applications. Both classification files have the same SHA-256 and use different model factories.

| Upstream code | How it ran | Result |
| --- | --- | --- |
| [PointNet++ 3.0.0](https://github.com/erikwijmans/Pointnet2_PyTorch/tree/b5ceb6d9ca0467ea34beb81023f96ee82228f626/pointnet2_ops_lib) | Original Python JIT loader with source globs, sibling include directory and CUDA flags. A second pass resolved the same module from setup.py without executing the file. | All 9 bindings passed on both paths. The original set abstraction and feature propagation layers passed through JIT. |
| [OpenPCDet batch point operators](https://github.com/open-mmlab/OpenPCDet/tree/233f849829b6ac19afb8af8837a0246890908755/pcdet/ops/pointnet2/pointnet2_batch/src) | The harness supplied the local source list to the generic loader. Clang resolved caller-owned outputs, integer status returns and dispatch. | All 9 bindings passed. The full detector and its other dependencies were outside this test. |

[The CPU checks](cloud.py) cover sampling, gather, grouping, radius queries, three nearest neighbors, interpolation and three gradient exports. Inputs have 64, 97 and 257 points, one or two batches and three to seven feature channels. Indices must agree exactly. FP32 absolute and relative tolerances are each 0.00002. The largest error over the extension and layer tests was 0.000000477. One OpenPCDet grouping gradient had a maximum error of 0.000000060 from source and zero from the wheel, consistent with FP32 atomic accumulation order. Calling a gradient kernel directly does not validate a training loop.

The compiler can resolve local path expressions and bounded source lists, including separate C++ and CUDA units, without a project registry. Host preconditions, stream identity and raw pointer layouts are checked. A strided input can be packed when the wrapper explicitly requests a contiguous copy. The compiler still rejects unrecognized build helpers, general C++ host code, external libraries and unsafe layouts. U03 remains partial at that broader scope.

Device code can compare widened FP32 values with bounded constants and one large finite upper bound. This covers the 1e40 nearest-neighbor initializer while preserving its ordering below positive infinity. Widened arithmetic feeding those comparisons is rejected. [Tests](../../tests/test_extension_transfer.py) also cover invalid source paths, stale tensor owners, oversized launches and unsupported tuning policies.

## PointMLP transfer

[The driver](holdout.py) uses the original point sampling extension with fallback disabled. Only the separate control run replaces sampling with CPU tensor operations. All other layers run on MPS in both runs. Each timed forward issued four compiled launches. Each result matched the control exactly, including all 102,400 part scores. Both placements produced the same output hashes. We used seeded initialization and synthetic clouds.

| Model | Input points | Output shape | Source placement | Dynamic placement |
| --- | ---: | --- | ---: | ---: |
| ModelNet40 PointMLP | 1,024 | 1 × 40 | 64.09 ms | 64.96 ms |
| ScanObjectNN PointMLP Elite | 1,024 | 1 × 15 | 47.99 ms | 47.95 ms |
| Part segmentation | 2,048 | 1 × 2,048 × 50 | 58.01 ms | 58.68 ms |

Times are synchronized medians of three warm forwards in the source checkout after one warmup. Setup, initialization, control computation and result transfer are excluded. The previous build stopped at import, so there is no speedup ratio.

## Triton and CuPy

[Kernel tests](kernels.py) run original functions in isolation. They do not exercise the complete training or video applications.

- [Unsloth](https://github.com/unslothai/unsloth/tree/3b5c6953379bf931470a810fb824c96c3a247448/unsloth/kernels) exact GeGLU previously failed at an NVVM absolute value intrinsic. FP32 absolute value, fused multiply-add and exponential now handle the emitted flush-to-zero variants. GeGLU, SwiGLU and residual RMSNorm passed at widths 17, 117 and 128. SwiGLU and RMSNorm already passed before this change.
- [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention/blob/11ea1b723300f63364be867d1775fc950fc61d51/fla/modules/activations/ops.py) builds a Cartesian grid of 30 configurations. The generic JIT loader previously rejected this decorator. The test supplies two false platform flags and an empty cache-options mapping through the new `tuning_globals` argument. The loader interprets the helper statically, retains four candidates with a 512-element tile and checks outputs before timing. All four configurations agreed at each size after adding 64-bit vector indexing and mixed-width shuffles. A third call reused a cached selection. The maximum sigmoid error was below 0.00000012. External settings still require explicit values.
- [SepConv](https://github.com/sniklaus/pytorch-sepconv/blob/f56efbbd672ce1a31a052940a6d771cc0ff388c5/sepconv_cuda.py) previously failed on import. The original forward now keeps live tensor owners through a Python launch wrapper alongside a typed scalar. It checks the current queue and a 512-thread limit. The 3 × 3 and 5 × 5 filters matched an FP64 CPU reference rounded to FP32 within 0.000001. External device pointers, arbitrary streams and CUDA parity remain open.

## Transformers attention

The previous build had no MetalPort route for a Transformers FlexAttention request. That baseline checks backend selection only. [The comparison](models.py) uses Transformers 4.57.3 with a 37-token prefix, a five-token cached continuation and one more token. It checks cache length and compares every logit with eager MPS at the same positions. These are fixed inputs, so the top choices measure agreement rather than free-running generation quality.

| Model | Weights | Attention calls | Largest absolute logit difference | Top choice |
| --- | --- | ---: | ---: | ---: |
| [Tiny-LLM](https://huggingface.co/arnir0/Tiny-LLM) | Pretrained, 12,988,992 parameters | 3 fused | 0.0000210 | 43/43 |
| [Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m) | Pretrained, 14,067,712 parameters | 18 native FP32 MPS | 0 | 43/43 |
| Doge | Initialized, 558,596 parameters | 6 fused | 0.000000462 | 43/43 |

Doge uses nonzero dynamic-mask coefficients, a 16-token top-k window and grouped heads. The compiler consumes the full model-generated four-dimensional bias, including its causal and per-head rules. The initial fused Pythia attempt missed the fixed tolerance with a maximum difference of 0.00655. The new route preserves eager reduction order for FP32 equal-head attention with additive FP32 masks and up to 1,048,576 score elements. This route uses native MPS matrix products and softmax. It makes no fused performance claim. The mask factory caps the initial dense mask at 16,777,216 elements. General block sparsity, arbitrary modifiers and gradients remain outside this path.

## Reproduce

Use a trusted checkout on Apple silicon with Clang. Review the [46 pinned files and their licenses](inputs.json) before running upstream Python. The fetch step checks hashes. The Triton tests need a trusted local worker running [triton_export.py](../../metalport/compiler/triton_export.py) with Triton 3.5.1. We used a network-disabled Linux container for compilation. The worker receives kernel definitions and signatures. The M5 executes the kernels.

```sh
python -m pip install 'torch==2.9.1' 'transformers==4.57.3' einops '.[compiler,cuda-source]'
python -m validation.round136.fetch
export PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
python -m validation.round136.cloud cloud.json
python -m validation.round136.holdout source.json source
python -m validation.round136.holdout dynamic.json dynamic
python -m validation.round136.models models.json
python -m validation.round136.kernels kernels.json /path/to/triton-worker
python -m unittest discover -s tests -p test_extension_transfer.py
python benchmarks/compatibility/run.py compatibility.json --seed 136033
python validation/round136/verify.py
```

The last command checks the saved evidence offline. The compatibility suite and regression tests are separate from the fresh inputs. [Qwen generation](../../evidence/round136/generate.json) and the [FastWan reference](../../evidence/round136/m5.md) check for changes on earlier workloads.
