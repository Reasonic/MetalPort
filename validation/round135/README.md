# Point Transformer on Apple M5

MetalPort ran the original [Point Transformer segmentation model](https://github.com/POSTECH-CVLab/point-transformer/blob/10d43ab5210fc93ffa15886f2a4c6460cc308780/model/pointtransformer/pointtransformer_seg.py) in both placement modes. It read the local [extension declaration](https://github.com/POSTECH-CVLab/point-transformer/blob/10d43ab5210fc93ffa15886f2a4c6460cc308780/lib/pointops/setup.py) without executing setup.py. The compiler linked seven C++ and six CUDA files, including six wrappers and a separate binding unit. All ten exports passed on the M5. The model, Python operator wrapper and CUDA sources were unchanged.

## Segmentation timing

The [previous development build](../../evidence/round135/before.json) rejected all five source projects in this round. We first added support for the extension, then measured the effect of checking barrier agreement across SIMD groups in parallel. The two measured builds differ only in this synchronization code. Both use PyTorch 2.9.1 on one 10-core M5 with 32 GiB and automatic CPU fallback disabled. This comparison is internal to MetalPort.

| Placement | [First working build](../../evidence/round135/segment.json) | Parallel checks | Speedup |
| --- | ---: | ---: | ---: |
| Dynamic | 1,338.28 ms | 223.36 ms | 5.99× |
| Source | 1,331.65 ms | 218.41 ms | 6.10× |

[The driver](segment.py) times a synchronized forward pass on 4,096 synthetic points and reports the median of five runs after one warmup. Each pass used 48 translated kernel launches. Import, compilation of the host plan, model construction and the reference pass are outside the timer. The first entry in each timing array is the warmup. The baseline is commit `82b8289`. The comparison uses identical initialization, inputs and driver code.

All 53,248 FP32 logits were byte-identical across both builds and placements. In a separate control pass we replaced only nearest-neighbor lookup and farthest-point sampling with independent PyTorch CPU calculations. All logits also matched that control exactly. The model has 7,767,729 initialized parameters and 13 output classes. This checks execution, reproducibility and numerical agreement. It does not measure pretrained segmentation quality or speed against NVIDIA or native MPS.

## Extension coverage

- [Point Transformer](../../evidence/round135/point.json) passed **30/30** function checks. Three shapes each cover nearest neighbors, farthest-point sampling and both forward and backward for grouping, interpolation, subtraction and aggregation. Nearest indices and sampling indices matched exactly. The [operator harness](pointops.py) uses PyTorch autograd as a CPU control for explicit backward launches. Requests for 101 neighbors exceed the upstream private heap of 100 entries and failed without touching either output.
- [ChamferDistancePytorch](https://github.com/ThibaultGROUEIX/ChamferDistancePytorch/tree/364c03c4ec5febc1e21068ffac362eca4a8f61d9) exercises four additional pairs of C++ and CUDA files. The compiler resolves integer status returns, legacy tensor data pointers and two launches per call. The 5D and 6D versions need 10,240 and 12,288 shared words per block. MetalPort moves these arrays and their access tracking into a separate region of GPU memory for each block.
- [Chamfer results](../../evidence/round135/chamfer.json) cover **24/32** shapes with matching bidirectional distances, exact indices and gradients. All 12 aligned shapes passed. Of 20 additional lengths, 12 passed. The other eight attempted to read uninitialized shared memory. The 2D, 5D and 6D upstream loops advance by four but use a dimension-specific mask for the remainder. For example, with 33 points the 2D source uses `33 - (33 & 2)` as the loop bound and reads four points from index 32. MetalPort rejects this case and preserves the four output buffers. These eight rejections count as unsupported inputs. The 3D version passed all eight shapes tested.
- [Regression tests](../../tests/test_compiler_project.py) cover private bounds, initialization, scratch limits, inactive lanes, divergent barriers, rollback across launches, missing symbols, ambiguous definitions, restricted paths and setup declarations. The setup test includes a top-level exception to verify the file was never executed.

## Reproduce locally

Use a trusted checkout on an Apple silicon Mac with Clang and Python 3.11 or newer. The [input manifest](inputs.json) pins the 31 upstream files by revision and SHA-256. Review their terms and the Python code before running the model. The fetch step downloads sources only. The driver is copied into the scratch project so MetalPort sees the original import layout. Choose fresh paths for report files on reruns.

```sh
python -m pip install 'torch==2.9.1' '.[compiler,cuda-source]'
python -m validation.round135.fetch
export PYTORCH_ENABLE_MPS_FALLBACK=0
python -m validation.round135.pointops point.json
python -m validation.round135.chamfer chamfer.json
for mode in dynamic source
do
    python -m metalport run --compiler --placement "$mode" --report "$mode-report.json" .cache/round135/app/segment.py "$mode.json"
done
python -m unittest discover -s tests -p test_compiler_project.py
```

To compare the same driver against the first working build, run it from a checkout of `82b8289` with the same inputs. Run `python3 validation/round135/verify.py` on the current checkout to verify the recorded [model results](../../evidence/round135/segment.json), [compatibility cases](../../evidence/round135/compatibility.json), [regressions](../../evidence/round135/validation.json) and [M5 reference](../../evidence/round135/m5.md) without a GPU or downloads.
