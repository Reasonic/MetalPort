# M5 checklist for rounds 174–203

**26 CuPy rounds passed. Three CUDA extension rounds passed in full and one had a discrepancy.** The [previous wheel](../../evidence/round174/before.json) at `a6cf5e6` stopped on the first error in six of seven test groups. It already ran the involution group, including both RedNet backbones. This is the first recorded coverage for those models.

These checks use original upstream files, seeded weights, synthetic inputs and independent CPU controls. The test code substitutes reference operations only in the CPU control models. The MPS models and kernels run unmodified. There is no NVIDIA execution baseline here. The inputs were used during development, so these results cannot predict the success rate for a new model.

## Per-round results

Each row covers source and dynamic placement, from both the checkout and the installed wheel. In each replay, **91 of 93 configurations** agreed with the mathematical reference across 216 compiled launches. The last column reports correctness against that reference. The maximum absolute error covers all four replays. Configurations count shapes, models or dtypes within a single replay. [Numerical results and dispatch counts](../../evidence/round174/replay.json) include the full error arrays.

| Round | Area | Focus | Configs | Max error | Result |
| ---: | --- | --- | ---: | ---: | --- |
| 174 | U04 | SAN subtraction zeropad forward | 2 | 0 | Pass |
| 175 | U04 | SAN subtraction refpad forward | 2 | 0 | Pass |
| 176 | U04 | SAN subtraction2 zeropad forward | 2 | 0 | Pass |
| 177 | U04 | SAN subtraction2 refpad forward | 2 | 0 | Pass |
| 178 | U04 | SAN aggregation zeropad forward | 2 | 2.38e-07 | Pass |
| 179 | U04 | SAN aggregation refpad forward | 2 | 4.77e-07 | Pass |
| 180 | U04 | SAN subtraction zeropad backward | 2 | 2.86e-06 | Pass |
| 181 | U04 | SAN subtraction refpad backward | 2 | 2.86e-06 | Pass |
| 182 | U04 | SAN subtraction2 zeropad backward | 2 | 9.54e-07 | Pass |
| 183 | U04 | SAN subtraction2 refpad backward | 2 | 9.54e-07 | Pass |
| 184 | U04 | SAN aggregation zeropad backward | 2 | 4.77e-07 | Pass |
| 185 | U04 | SAN aggregation refpad backward | 2 | 9.54e-07 | Pass |
| 186 | U04 | SAN pairwise classifier | 1 | 1.49e-08 | Pass |
| 187 | U04 | SAN patchwise classifier | 1 | 1.86e-08 | Pass |
| 188 | U04 | Involution biased forward | 2 | 1.91e-06 | Pass |
| 189 | U04 | Involution input and weight gradients | 2 | 0 | Pass |
| 190 | U04 | Involution MMCV block and RedNet backbones | 4 | 5.72e-06 | Pass |
| 191 | U04 | shared DLPack storage | 3 | 0 | Pass |
| 192 | U04 | DLPack copy isolation | 3 | 0 | Pass |
| 193 | U04 | offset buffer ownership | 3 | 0 | Pass |
| 194 | U04 | borrowed PyTorch stream | 3 | 0 | Pass |
| 195 | U04 | native stream handoff | 3 | 0 | Pass |
| 196 | U04 | explicit launch and event ordering | 3 | 0 | Pass |
| 197 | U04 | positional tensor launch | 3 | 0 | Pass |
| 198 | U04 | shared tile with cached reads | 3 | 0 | Pass |
| 199 | U04 | optional RawModule and RawKernel bias | 3 | 0 | Pass |
| 200 | U03 | Swin partition | 8 | 0 | Pass |
| 201 | U03 | Swin partition backward | 8 | 0 | Pass |
| 202 | U03 | Swin merge square grids | 8 | 0 (square only) | 6 pass, 2 mismatches |
| 203 | U03 | Swin merge backward | 8 | 0 | Pass |

## CuPy model coverage

**174–185.** [SAN operators](neighborhood.py) build CUDA source from runtime parameters. The loader now follows a local kernel factory across files. Six forward cases and six explicit gradient cases exercise subtraction, two-input subtraction and weighted aggregation with zero and reflection padding. Two spatial sizes include dilation one and two. CPU unfold and autograd provide the controls. The backward tests invoke the published backward methods directly in inference mode.

**186–187.** The [SAN-10 classifiers](classify.py) use the upstream pairwise and patchwise layer counts, kernel sizes and 1,000-class heads. Their 128×128 runs invoke 30 and 10 compiled kernels respectively. Both preserved all five top predictions with a worst logit error below 0.00000002. A local factory switch can now follow the input's device when the two branches differ only by `.cuda()` placement.

**188–190.** [Involution and RedNet](involution.py) cover bias, input and weight gradients, stride-two downsampling and a complete MMCV block. The RedNet-26 and RedNet-50 backbones execute nine and 17 CuPy kernels on 96×96 images. All four stages of both models agreed with CPU grouped unfold within 0.00000071. The classification heads and pretrained accuracy were outside this test.

## CuPy interop

**191–196.** [Storage tests](exchange.py) exercise a controlled third-party-style producer using a PyTorch-backed Metal DLPack export. They check write sharing, copy isolation, positive offsets, rejected aliases and expired owners. [Queue tests](multiqueue.py) check both explicit and scoped dispatch across two native MPS queues with event fences. Each placement and build records 18 native waits. Opaque handles retain local owners. CUDA driver addresses, foreign queues and unrestricted producers remain unsupported.

**197–199.** [Runtime compilation](launches.py) covers positional tensor arguments, keyword launches with dynamic shared memory and read-only loads, and optional bias arguments. Each cached module and raw kernel switches between missing, present and missing bias. An unconditional null read must fail without changing the destination. Precompilation without launch arguments is unsupported for nullable kernels.

## Swin window merge

**200–203.** The [original Swin extension](windows.py) exercises four C++ bindings with typed outputs allocated inside branches, three-dimensional launches and cached reads. All 24 square-grid checks were exact across FP16 and FP32. On an 8×12 input with 4×4 windows, partition and both explicit backward operators also agreed exactly.

**Round 202 remains open for rectangular merging.** The [upstream merge kernel](https://github.com/microsoft/Swin-Transformer/blob/f82860bfb5225915aca09c3227159ee9e1df874d/kernels/window_process/swin_window_process_kernel.cu#L110-L119) uses the count of window rows as the row stride. There are two rows and three columns in this test. MetalPort matched a separate reproduction of the published address formula exactly. Roughly half of the 6,912 output values disagreed with a correct reshape and roll. Both dtype failures are included in the replay. The compiler preserves the source's indexing. Avoid this kernel for rectangular grids.

## Regression checks

Each of 30 seeds passed the same [400 compiler cases](../../benchmarks/compatibility/README.md) with fresh values. The [ledger](../../evidence/round174/rounds.json) records hashes, counts and maximum errors for 12,000 executions across four development runtime hashes. The focused checks above are separate. The final checkout and wheel produced identical [seed 203033 reports](../../evidence/round174/compatibility.json) and [709 passing unit tests each](../../evidence/round174/validation.json). Both [Qwen paths](../../evidence/round174/generate.json) reproduced the reference 32 tokens and logits digest. The [M5 benchmark](../../evidence/round174/m5.md) reproduced the prior FastWan video digest. The installed wheel also [replayed rounds 144–173](../../evidence/round174/previous.json) successfully in both placements, using the previous validation inputs and cached Triton compiler responses. The individual replay times include reference work and compilation.

## Reproduction

Run `python -m validation.round174.verify` at the repository root for the offline audit. This requires only the standard library.

For live tests use an MPS Mac with a CUDA-capable Clang frontend. The [manifest](inputs.json) pins 22 upstream files and two source archives. The [fetcher](fetch.py) checks SHA-256 and stages the unmodified RedNet files alongside the MMClassification builder and base class. Only the required Python sources are extracted. Review the sources before executing them. No upstream setup script runs.

```sh
python -m pip install 'torch==2.9.1' 'torchvision==0.24.1' '.[compiler,cuda-source]' \
  'addict==2.4.0' 'yapf==0.43.0' 'termcolor==2.5.0' packaging pyyaml Pillow opencv-python
python -m validation.round174.fetch
export PYTHONPATH="$PWD" PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
python -m validation.round174.run outputs/replay174
python -m unittest discover -s tests
python benchmarks/compatibility/run.py outputs/replay174/compatibility.json --seed 203033
```

The ordinary run covers 28 rounds. Run `python -m validation.round174.run outputs/replay174 --native` in a separate environment with the [verified native PyTorch revision](../../COMPATIBILITY.md#native-queues-and-allocator) for rounds 195–196. The recording used PyTorch 2.14.0 for those two tests only. For an installed wheel, prepend its installation directory to `PYTHONPATH`, use `python -P -m` and check the runtime log in the output directory. For a seed sweep use the round number multiplied by 1,000 plus 33.
