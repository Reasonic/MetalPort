# 50 compatibility rounds on the Apple M5

**50 previously rejected operations passed on PyTorch 2.9.1 and 2.14.0.** These are operation-level regressions selected during development. They measure specific gaps in four partial areas. They do not establish support for 50 applications or close a whole compatibility milestone.

| Rounds | Area | What ran on the Mac | Result per build and seed |
|---|---|---|---|
| 1–20 | U01 and U04 | CUDA device functions in a kernel and through CuPy RawModule | 40 launches, 259 values each |
| 21–32 | U07 | Score modifiers as functions and tensor methods, with first and second derivatives | 168 output and derivative tensors |
| 33–50 | U11 | In-place updates through strided, transposed state views | 108 successful replays and 108 failed reads with full rollback |

[Run the panel](bridges.py) with the optional compiler installed, Clang available, assertions enabled and MPS fallback disabled. Each destination must be a new file.

```sh
python -B -m benchmarks.field.bridges after.json
python -B -m benchmarks.field.bridges fresh.json --seed 286301
python -B -m benchmarks.field.bridges example.json --only score/atanh
```

For the baseline, unpack `git archive 0757f19 metalport` into a separate directory. From the current checkout, run `PYTHONPATH=/path/to/unpacked python -B benchmarks/field/bridges.py baseline.json --survey` with the same compiler dependencies installed. Survey mode records unsupported operations and keeps numerical failures fatal.

## Evidence

| PyTorch | [Baseline commit](https://github.com/Reasonic/MetalPort/commit/0757f19da40b01a5b1f3603c849cb7df054f6566) | Same inputs, seed 491823 | New inputs, seed 286301 |
|---|---|---|---|
| 2.9.1 | [0/50](../../evidence/field/bridges/before-2.9.1.json) | [50/50](../../evidence/field/bridges/after-2.9.1.json) | [50/50](../../evidence/field/bridges/fresh-2.9.1.json) |
| 2.14.0 | [0/50](../../evidence/field/bridges/before-2.14.0.json) | [50/50](../../evidence/field/bridges/after-2.14.0.json) | [50/50](../../evidence/field/bridges/fresh-2.14.0.json) |

For each round we reproduced a rejection, checked the relevant compiler or state guard, applied one operation rule and retried the same case. The final files come from clean processes running the entire panel. We repeated the panel after the last state guard change and compared every saved result. Round 1 needed the local LLVM dependency on the Python path. Round 11 caught a C++ declaration order error. Round 21 needed single-threaded autograd scheduling to expose the second-backward dispatch counter to the test. All three retries passed.

**CUDA and CuPy.** The [device prelude](../../metalport/compiler/frontend.py) uses constrained FP32 overloads to avoid converting unsupported double arguments. The two entry points use different launch widths and must return identical values. Both are compared with CPU FP64 over bounded finite inputs. Maximum absolute error across the four final panels was below 3.1e-7. This does not verify exact NVIDIA intrinsic rounding, subnormal handling or exceptional inputs.

**Attention.** The [score rules](../../metalport/compiler/score_unary.py) pair each forward expression with its first and second derivative. We compared grouped-query outputs, gradients and Hessian-vector products for Q, K and V with CPU FP64 autograd on inputs inside the valid domain. Maximum absolute error was below 4e-8. The [regression suite](../../tests/test_bridge_operators.py) also checks dynamic fusion, rejects a logit clipping argument and exercises a third seed. Arbitrary score programs, singular inputs, derivatives beyond second order and discrete routing remain outside this result.

**State.** The [export guard](../../metalport/graph_dynamic.py) allows selected shape-preserving updates only for declared floating-point state. We used three dynamic widths in staged and journal modes. After each write an invalid read had to leave the entire input unchanged. A valid retry had to equal eager MPS exactly, including the returned view after the original state was cleared. The saved panel uses FP32. The regression suite repeats the update tests with FP16 and BF16, and checks rejection of undeclared state and integer updates. General GPU graph capture, concurrent RNG and unrestricted aliasing remain open.

## Round log

The numbers below follow the order in the evidence files. Each row passed on both builds and both seeds. The new seed uses the same operation list.

| Round | Area | Previously rejected operation | Change |
|---:|---|---|---|
| 1 | U01, U04 | `asin` | Typed FP32 overload |
| 2 | U01, U04 | `acos` | Typed FP32 overload |
| 3 | U01, U04 | `sinh` | Typed FP32 overload |
| 4 | U01, U04 | `cosh` | Typed FP32 overload |
| 5 | U01, U04 | `asinh` | Typed FP32 overload |
| 6 | U01, U04 | `acosh` | Typed FP32 overload |
| 7 | U01, U04 | `atanh` | Typed FP32 overload |
| 8 | U01, U04 | `expm1` | Typed FP32 overload |
| 9 | U01, U04 | `rsqrt` | Typed FP32 overload |
| 10 | U01, U04 | `rint` | Typed FP32 overload |
| 11 | U01, U04 | `fmod` | Typed FP32 overload |
| 12 | U01, U04 | `sinpif` | Trigonometric helper |
| 13 | U01, U04 | `cospif` | Trigonometric helper |
| 14 | U01, U04 | `sincosf` | Trigonometric helper |
| 15 | U01, U04 | `__sincosf` | Trigonometric helper |
| 16 | U01, U04 | `__tanf` | Device intrinsic lowering |
| 17 | U01, U04 | `__powf` | Device intrinsic lowering |
| 18 | U01, U04 | `__fdividef` | Device intrinsic lowering |
| 19 | U01, U04 | `__frcp_rn` | Device intrinsic lowering |
| 20 | U01, U04 | `__fsqrt_rn` | Device intrinsic lowering |
| 21 | U07 | `asin` | Metal expression, slope and curvature |
| 22 | U07 | `acos` | Metal expression, slope and curvature |
| 23 | U07 | `acosh` | Metal expression, slope and curvature |
| 24 | U07 | `atanh` | Metal expression, slope and curvature |
| 25 | U07 | `sinh` | Metal expression, slope and curvature |
| 26 | U07 | `cosh` | Metal expression, slope and curvature |
| 27 | U07 | `tan` | Metal expression, slope and curvature |
| 28 | U07 | `logit` | Metal expression, slope and curvature |
| 29 | U07 | `neg` | Metal expression, slope and curvature |
| 30 | U07 | `frac` | Metal expression, slope and curvature |
| 31 | U07 | `deg2rad` | Metal expression, slope and curvature |
| 32 | U07 | `rad2deg` | Metal expression, slope and curvature |
| 33 | U11 | `sub_` | Floating-point state update with rollback |
| 34 | U11 | `div_` | Floating-point state update with rollback |
| 35 | U11 | `addcmul_` | Floating-point state update with rollback |
| 36 | U11 | `addcdiv_` | Floating-point state update with rollback |
| 37 | U11 | `lerp_` | Floating-point state update with rollback |
| 38 | U11 | `clamp_` | Floating-point state update with rollback |
| 39 | U11 | `clamp_min_` | Floating-point state update with rollback |
| 40 | U11 | `clamp_max_` | Floating-point state update with rollback |
| 41 | U11 | `relu_` | Floating-point state update with rollback |
| 42 | U11 | `sigmoid_` | Floating-point state update with rollback |
| 43 | U11 | `tanh_` | Floating-point state update with rollback |
| 44 | U11 | `sqrt_` | Floating-point state update with rollback |
| 45 | U11 | `rsqrt_` | Floating-point state update with rollback |
| 46 | U11 | `abs_` | Floating-point state update with rollback |
| 47 | U11 | `neg_` | Floating-point state update with rollback |
| 48 | U11 | `pow_` | Floating-point state update with rollback |
| 49 | U11 | `exp_` | Floating-point state update with rollback |
| 50 | U11 | `log_` | Floating-point state update with rollback |
