# Which CUDA device functions run on the M5?

**277 of 400 machine-code kernels passed, up from 201.** This closes 76 of the previous 199 rejections. Every previous pass held on the same files and input seeds. Results are per PyTorch build, on one Apple M5 with macOS 26.6.2, Python 3.13.9 and implicit MPS CPU fallback disabled.

| What the loader found | Before | Now | Still rejected |
| --- | ---: | ---: | ---: |
| Entry with internal device functions | 13 | 49 | 22 |
| Entry without internal functions | 188 | 228 | 65 |
| Rejected before instruction decoding | 0 | 0 | 36 |
| **Machine code alone** | **201** | **277** | **123** |

The primary panel added 44 kernels and the reserve added 32. Standalone cubins and machine-code-only fatbins passed the same 125 primary and 152 reserve kernels. With embedded PTX, all 400 still passed. The [complete panel](BINARY.md#results-on-apple-m5) counts the same operators in five layouts. These are fixed kernel fixtures. We did not measure full models, throughput or equivalence with an NVIDIA GPU.

## What changed

Previously, 13 kernels could finish if their inputs avoided an internal device call. Reaching the call caused a rollback. The [translator](../../metalport/compiler/sass_calls.py) now reads the actual function bodies. It checks direct relative targets, branches inside the callee and the terminal return. It makes a separate copy for each call site and checks both words of the return address before the caller resumes. A corrupt return cancels the launch and preserves the original buffers.

The [control-flow checks](../../metalport/compiler/sass_cfg.py) follow assignments across conditional instructions, pointer updates and joins. These changes also helped 40 additional kernels without internal functions. [Integer instructions](../../metalport/compiler/sass_integer.py) cover selected register-pair operations and carry propagation. The [floating-point decoder](../../metalport/compiler/sass_float.py) handles selected reciprocal, division and square-root sequences. For the supported division check it conservatively selects the normalization path outside a bounded exponent range. The NVIDIA hardware predicate threshold remains unverified.

## Did the helpers actually run?

There are **115 static calls** across the 49 passing kernels with helpers. The [path probe](sm89_paths.py) changes the expected return address of one inlined site at a time to an impossible odd byte offset. A device assertion identifies a reached return. A launch that bypasses the site must still match its reference. These diagnostics run separately from the unmodified binaries.

| Inputs | Sites reached | Kernels reaching a helper |
| --- | ---: | ---: |
| Standard field tests | 9/115 | 4/49 |
| Including 20 additional cases | 38/115 | 24/49 |

All 20 extra cases matched the CPU outputs exactly on the original cubins. They use large index widths with small buffers, unusually large or small operands, and zero optimizer states. **77 sites remain unobserved** on these inputs. The compiler translated them, but the field runs alone cannot establish their numerical behavior.

As a separate check, [three real cubins](sm89_calls.py) used four widths from `2**32 + 17` to `2**62 - 1`. Changing only the instruction that materializes the return address caused all 12 wide launches to fail without changing any input or output. A small width bypassed the corrupted instruction path in all three. [Unit tests](../../tests/test_sass_calls.py) also change a callee body, exercise two continuations, corrupt each return word and check rollback after a prior write.

## Accuracy checks

- On the two standard inputs, 57 of the 76 additions had zero maximum error. The largest absolute difference among the additions was below 0.00000191. The original FP32 comparison uses both relative and absolute tolerances of 0.00003.
- [Twenty extra pairs of seeds](sm89_replay.py) covered the 76 additions and the 13 previous bypasses in both machine-code layouts. Each build completed 7,200 launches and 8,930 short-buffer checks. The previous 200 nested-loop cases also passed unchanged.
- A backward upsampling kernel uses floating-point atomic addition. The maximum error can vary between launches. The [repeated-launch control](binary_order.py) now checks all five layouts. Only primary 150 may vary, only in the maximum absolute error, and each reported value must have been observed on that layout with the same runtime. We ran 256 repeats per input and layout on 2.9.1 and 2,048 on 2.14.0. The shorter run on 2.14.0 saw only one maximum on the standalone cubin, so we repeated the full control with more samples. The default audit still checks strict equality without a control.

The extra tests exposed a bug in primary 15 and reserve 34 and 195. A subnormal input could be treated as zero and turn an expected one into zero. The corrected code compares the magnitude bits for the supported zero predicates. Rounded multiplies use native operations for normal ranges and [integer arithmetic](../../metalport/compiler/directed.py) near range limits. A separate regression test checks 1,048,576 FP32 products.

| Additional arithmetic comparisons per build | Values checked |
| --- | ---: |
| Signed 64-bit divide and remainder | 12,582,912 |
| Unsigned 64-bit divide and remainder | 12,582,912 |
| FP32 division | 6,299,136 |
| FP32 reciprocal and square root | 2,097,152 |
| Directed FP32 fused multiply-add | 393,216 |

The [division probes](sm89_calls.py) use five separately assembled kernels. Two more cubins cover reciprocal and square root. Integer references use Python arithmetic with truncation toward zero. Zero integer divisors and signed overflow are excluded. Floating results are compared by bits, including signed zeros and infinities, with NaNs compared by category. [Directed FMA](directed_fma.py) uses an independent integer reference and a PTX input. The 27 compiler suites passed 183 tests on PyTorch 2.9.1 and 182 on 2.14.0. The extracted wheel repeated those passes plus four [report integrity checks](../../tests/test_sm89_evidence.py) on each build. One composition test on 2.14.0 requires Transformers 4.57 and was skipped.

## Remaining work

Of the 36 loader rejections, 30 fail the single-entry executable check, three fail entry metadata checks, two have unsupported sections or relocations and one has an invalid parameter table. Of 87 translation rejections, 22 contain device functions. Their first errors include unsupported conversions, tail calls, inconsistent register or address state at joins and expansion limits. Three stop at opcode `0x7310` on paths converting between single and double precision. Each needs its downstream operations and precision checked too.

Nested and indirect device calls, general linking, other GPU targets and NVIDIA driver comparisons remain open. The [raw reports](../../evidence/field/sm89-calls/) record the binary hashes and first rejection for each case. The [previous panel](../../evidence/field/sm89-loops/) supplies the baseline.

## Reproduce

Run the [binary panel and control](BINARY.md#reproduce-the-test) first, using the compiler dependencies and the same CUDA 12.6.85 assembler for test fixtures. If a layout never shows variation on primary 150, increase the number of repeats for the independent control. The assembler is needed only to regenerate the fixtures.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
f=.cache/call-probes
python -m benchmarks.field.sm89_calls "$f" --emit
python -m benchmarks.field.sm89_paths "$f" --emit
for src in "$f"/*.ptx; do
    ptxas -arch=sm_89 "$src" -o "${src%.ptx}.cubin"
done
python -m benchmarks.field.sm89_calls "$f" --cases 24576 --dest outputs/binary/calls.json
python -m benchmarks.field.sm89_paths "$f" --binary outputs/binary/local.json --dest outputs/binary/paths.json
python -m benchmarks.field.sm89_replay outputs/binary/local.json outputs/binary/replay.json
```

To audit the checked-in reports without a GPU, run `python -m benchmarks.field.verify_sm89_calls`. Add `--root .cache/binary --fixtures .cache/call-probes` to rehash the local binary files and inspect the function tables.
