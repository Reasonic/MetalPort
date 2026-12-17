# Attention gradients and compiler transfer on M5

The tests ran on one 10-core Apple M5 with 32 GiB, PyTorch 2.9.1 and automatic MPS fallback disabled. [Regression counts](../../evidence/round133/validation.json) and [the existing 400 compiler cases](../../evidence/round133/compatibility.json) are separate from the new cases below.

## Attention

Three probes failed on the [v0.31 benchmark wheel](../../evidence/round133/probe-before.json) and passed on the [v0.32 wheel](../../evidence/round133/probe-after.json). They check reading alternate features of Q, K and V, differentiating a modified score, and training a broadcast additive bias.

[All 54 comparisons](../../evidence/round133/accuracy.json) passed. Each used two batches, four query heads and two KV heads. We crossed six geometries with three dtypes and three mask configurations. Keys ranged from 1 to 257 tokens and head widths from 7 to 256. A separate dense PyTorch FP64 CPU calculation evaluated the same rounded inputs and upstream gradients, including fully masked rows. The loss included both attention output and natural-log normalization. Results below give the largest absolute differences across shapes. Each element had to satisfy `absolute error <= atol + rtol * abs(reference)`. The table rounds error bounds upward.

| Input | Output | Q gradient | K gradient | V gradient | FP32 bias gradient | Absolute and relative tolerance for input dtype |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 5.42e-7 | 1.12e-6 | 1.14e-6 | 9.46e-7 | 3.13e-6 | 2e-5 |
| FP16 | 9.03e-4 | 4.85e-4 | 9.70e-4 | 1.42e-3 | 3.59e-6 | 1e-3 |
| BF16 | 4.17e-3 | 5.15e-3 | 7.66e-3 | 1.10e-2 | 2.71e-6 | 8e-3 |

Bias and normalization use the FP32 tolerance in every row. The largest normalization error was below 7.1e-7. Low-precision training inputs are promoted to FP32 for computation. The output and input gradients are cast back. These checks cover numerical agreement on selected cases. Inference timings are [measured separately](../../evidence/round133/m5.md).

The backend differentiates the supported scalar FX operations and recomputes visible scores during backward. It saves a maximum and inverse sum separately so a large common score offset cannot erase the normalization. The [training check](../../evidence/round133/training.json) compared three SGD steps with a CPU FP64 control. The largest absolute difference in updated weights was below 3.63e-8. We also recorded tensors saved by autograd, including inputs, output and three FP32 statistics per row. With four heads of width 32, increasing sequence length from 512 to 2,048 raised saved tensor storage from 1.02 to 4.09 MiB. A dense FP32 matrix of scores alone would take 64 MiB at 2,048 tokens. This measure excludes temporary buffers and driver allocations. A trainable additive mask also uses a dense FP32 gradient scratch buffer capped at 16,777,216 entries. Maximum-score gradients, higher derivatives, arbitrary captured parameters and gradient tracking through cache mutation are outside this contract.

[Regression tests](../../tests/test_attention_grad.py) also exercise an unchanged FlexAttention import in a training module, a real BlockMask, trainable projection weights, saved tensor mutation and a large logit offset. Both rotary conventions were tested with a page-crossing append through noncontiguous cache views. The comparison checks the packed path, untouched features and rejection of overlapping writes.

## Triton and CUDA source

The same two [fresh Triton programs](move.py) were exported from upstream Triton 3.5.1 for five storage types each. The [v0.31 benchmark wheel](../../evidence/round133/triton-before.json) ran 6 of 10 variants. [v0.32](../../evidence/round133/triton-after.json) ran all 10, producing exact values in 40 variant and length combinations. Each masked copy covers five lengths and each full tile permutation covers three. These are small kernel tests. No NVIDIA device was used.

The [source tests](../../tests/test_compiler_widths.py) exercise all four 64-bit bit operations on 72 values each, stride and rank expressions in a CUDA extension with nested includes, and CuPy module preparation with two named instantiations. Invalid widths, directory links, parent traversal, invalid axes and compiler logging have negative controls. The compiler still requires validated operations, compatible storage and bounded launches.

## Reproduce

Install the compiler extras and run from the repository root on an Apple silicon Mac. For Triton, copy [the exporter](../../metalport/compiler/triton_export.py), [export.py](export.py) and [move.py](move.py) together into a trusted Linux environment with Triton 3.5.1. Run `python export.py > programs.json` and transfer that file back to the Mac. The export is source-bound and checked before launch.

```sh
python -m pip install 'torch==2.9.1' '.[compiler,cuda-source]'
export PYTORCH_ENABLE_MPS_FALLBACK=0
python -m validation.round133.probe probe.json
python -m validation.round133.attention accuracy.json
python -m validation.round133.training training.json
python -m validation.round133.transfer programs.json transfer.json
python -m unittest discover -s tests -p 'test_attention_grad.py'
python -m unittest discover -s tests -p 'test_compiler_widths.py'
python benchmarks/compatibility/run.py compatibility.json --seed 133031
```

Use the [compiler benchmark setup](../../benchmarks/compatibility/README.md) for its input corpus. The [community benchmark](../../benchmarks/community/README.md) covers inference and the optional FastWan clip. The [Qwen generation check](../../evidence/round133/generate.json) compares the reserved and packed paths against [the earlier 32-token reference](../../evidence/round129/generate.json).

## Check the release

The earlier v0.31 benchmark wheel matches the runtime digest in its M5 report. The v0.31 Git tag contains duplicate helper definitions that cause Clang to reject CUDA compilation. That tag is unchanged. v0.32 removes the duplicates. To check a built wheel against a release and the benchmark digest, install the wheel into an empty target directory, then run the verifier below. It checks all shipped Python, CUDA and Metal runtime files.

```sh
python -m pip wheel --no-deps -w dist .
python -m pip install --no-deps --target wheel-check dist/metalport-0.32.0-py3-none-any.whl
python validation/round133/verify_release.py HEAD wheel-check evidence/round133/m5.json
```
