# Real CUDA kernels on an Apple M5

[Eleven machine-code targets](ARCHITECTURES.md) · [Attention and cache checks](ATTENTION_REPLAY.md) · [Packed projections](CACHE_LAYOUTS.md) · [CUDA counters, Triton and Gloo](TRANSFERS.md) · [ONNX video and image models](INTERCHANGE_VIDEO.md)

[Full DeepSeek-V3 generation and four new Mamba checkpoints](STREAMING.md) complete the P15 check and test the same streaming code across models.

The [200 replay and attention cases](COMPACT.md), [50 indexed cases and 12 pretrained classifiers](INDEXED.md) and the [cached generation panel](CONTINUITY.md) cover two PyTorch builds. In the [binary tests](BINARY.md), [**all 400 kernels**](SM89_FINAL.md) ran both with embedded PTX and from standalone SM89 machine code. The source panels below count a different task.

**177 of 200** fresh kernels compiled on the [published revision](https://github.com/Reasonic/MetalPort/commit/adfaebe74fda953688613a4c93d30b2359618eec). After compiler changes, **200 of 200** compiled and matched CPU references through both the direct compiler and the CuPy adapter. We then opened a second panel. **192 of 200** compiled on first contact with that revision. That 96% is the more useful indicator of how the changes transferred.

The runs used one 10-core Apple M5, 32 GiB of unified memory, macOS 26.6.2, Python 3.13.9 and PyTorch 2.9.1. Implicit MPS CPU fallback was disabled. CPU references, source compilation, validation and explicitly staged communication still use the CPU. NVIDIA's NVRTC compiled device source to PTX offline. No NVIDIA GPU executed the kernels.

[Full decoder and attention transfer](TRANSFER.md) · [Earlier compatibility results](EXTENDED.md) · [Native graph replay](REPLAY.md) · [Run the tests](#reproduce) · [Raw results](../../evidence/field/) · [Checklist](../../CHECKLIST.md#partial-items) · [Community performance results](../../PERFORMANCE.md#current-m5-benchmark)

[50 compatibility fixes](PORTFOLIO.md) include exact replay of seven pretrained vision models on each build.

[PTX replay](PTX.md) measures how many of the same kernels work when only NVIDIA-generated assembly is available. [CUDA binary tests](BINARY.md) score embedded PTX and standalone machine code separately.

## CUDA panels

| Frozen input set | Published | After primary fixes | After both rounds | Numerical checks |
| --- | ---: | ---: | ---: | --- |
| [Primary](kernels.json), 16 projects, 82 files | [177/200](../../evidence/field/before.json) | 200/200 | [200/200](../../evidence/field/main.json) | [Direct](../../evidence/field/primary-native.json) and [CuPy](../../evidence/field/primary-cupy.json) |
| [Reserve](reserve.json), 5 projects, 45 files | [187/200](../../evidence/field/prior-reserve.json) | [192/200](../../evidence/field/blind.json) | [200/200](../../evidence/field/held.json) | [Direct](../../evidence/field/reserve-native.json) and [CuPy](../../evidence/field/reserve-cupy.json) |

The middle columns count successful Metal builds. We wrote CPU references and launch fixtures for the final numerical tests. The kernel bodies are unchanged. The fixtures supply small valid shapes, layouts, launch sizes and template arguments. An application still needs its host code, dependencies and data layouts to work.

### How we selected the kernels

1. Start with [904 pinned files from 20 projects](files.json). Extract standalone global device functions from production CUDA source. The [parser](corpus.py) supports a limited grammar and up to three simple type parameters instantiated with float. It supplies fixed-width types and small declaration profiles for Kaldi, Caffe and CNTK.
2. Strip comments and whitespace for body comparison. Exclude the [1,015 previously recorded body hashes](../../evidence/field/selection.json) and duplicate bodies within this collection. This left 1,072 candidates from 19 projects. A different body can still implement a familiar algorithm. Several projects also appear in earlier tests.
3. Submit those fragments to [NVRTC 12.6.77](nvrtc.py) targeting compute capability 8.9 in a network-disabled container. [403 produced PTX, 652 returned compiler diagnostics and 17 returned no result](../../evidence/field/discovery.json). Missing headers and helpers account for many rejections. The panel measures this compilable subset. It would be misleading to use 200/200 as a success rate for all the files we found.
4. [Rank eligible entries by hash within projects and interleave them](freeze.py) before testing MetalPort. Take the first 200 and keep the next 200 in reserve. The reserve contains different bodies from five of the same projects. It is weighted toward Kaldi and Caffe. Standalone NVRTC runs reconfirmed all 400 entries with identical input hashes. Three CNTK pooling functions emitted different PTX text hashes on recompilation. The two compiler records are retained.

The compiler changes cover pointer provenance, bounds and alias checks, mixed shared and global memory, block synchronization, packed transfers, launch-time specialization and bounded arithmetic. The runtime does not consult panel indices, project names or expected results.

### What the runs checked

- Each API executed 806 positive launches across the 400 entries. Two sizes cover every kernel. Primary 150 has an extra direction and reserve 58 has three branches. Two additional primary 159 launches intentionally hit a shared-memory hazard at 11 features. Both were rejected. The [numerical harness](numerical.py) compares every tensor, including untouched inputs and padding. FP32 outputs generally use an absolute and relative tolerance of 0.00003. Integer and byte copies must match exactly.
- The [direct](../../evidence/field/guard-native.json) and [CuPy](../../evidence/field/guard-cupy.json) negative tests shortened writable buffers in 926 launches per API. All were rejected with the backing storage unchanged.
- [Three remaining eligible Kaldi kernels](../../evidence/field/strides.json) ran outside the two panels. Tests varied row pitch, source and destination increments, and gather indices. All 48,600 positive launches were exact and 10,800 invalid destinations were rejected.
- [CNTK sparse operations](sparse.py) illustrate the effect of missing context. We returned to all 29 fragments using the project's sparse index type, including two for which NVRTC originally returned no result. With only the index declarations both compilers built [23/29](../../evidence/field/sparse.json). Adding reviewed float overloads and two sparse helpers brought [NVRTC](../../evidence/field/nv-sparse-full.json) and [MetalPort](../../evidence/field/sparse-full.json) to 29/29. The harness reconstructs three token-pasting macros from pinned headers. Raw unrestricted preprocessing remains outside the supported subset. [606,208 checks](../../evidence/field/sparse-checks.json) against [CPU references](sparse_checks.py) cover optimizers, sparse matrix operations, sparse labels and prediction gradients. Cases with conflicting upstream writes use a single writer or a single column. Those inputs cannot establish correctness for racing launches.

### Longer runs

The [stress report](../../evidence/field/stress.json) counts individual launches. Each CUDA batch includes 403 checks across 400 kernels. Dimensions and inputs vary by seed. The two extra branches on reserve entry 58 and the second direction on primary entry 150 explain the difference.

| Run | Samples checked | Outcome |
| --- | ---: | --- |
| Direct CUDA, 2,400 batches | 967,200 | All passed |
| CuPy before the single-column fix, 2,283 batches | 920,049 | 34 rejections, all in reserve entry 66 |
| CuPy after the fix, 2,400 batches | 967,200 | All passed, including the 34 rejected inputs |
| Triton pointwise, 2,400 batches | 480,000 | All passed, including 24,220 with nonfinite reference results |
| Looped reductions, 64 elements per tile | 21,440 | All passed |
| Extension wrappers, 3,200 batches | 643,200 | All 201 exports passed |
| Decode attention and first derivatives | 27,925 | All passed against the higher precision score reference, including 7,008 at 32,767 tokens |
| New mixed attention configurations on the final wheel | 10,000 | All passed against the higher precision score reference |

The CuPy runs started at the same seed. The earlier run stopped at its time limit. The revised run covered the entire earlier range plus 117 batches. Comparisons against eager FP32 still have [known attention differences](#attention).

### Precision and template arguments

Of 548 additional integer and double instantiations of 274 templates, [NVRTC accepted 518](../../evidence/field/nv-types.json). A [development build](../../evidence/field/types-before.json) compiled 444 of those. The [updated compiler](../../evidence/field/types.json) compiled all 518. Execution coverage is smaller.

- [81 integer specializations](../../evidence/field/integer.json) passed 165,888 exact checks. Initial CPU expectations for unpooling, fully masked rows and hardmax were wrong after quantization. We recomputed the decisions from the integers supplied to the GPU, including the hardmax reduction's tie order, and reran the same seeds.
- [274 double specializations](../../evidence/field/double.json) passed 141,312 checks against FP32-derived inputs and CPU expectations. These are cross-precision tests. The harness accounts for byte-level packet sizes, including two source kernels which copy only a prefix for double inputs. [19 additional launch recipes](../../evidence/field/alternate.json) passed 9,500 checks.
- A separate [binary64 test](precision.py) sent raw double bit patterns through integer buffers and compared seven operations to NumPy for 1,310,720,000 values per operation on a development build. Square root and absolute value matched bitwise on those inputs. The other functions had relative error below 2e-15, or 2e-14 for power. Six invalid cases were rejected. The [final wheel rerun](../../evidence/field/precision.json) used a fresh seed and passed the same limits. This is bounded software arithmetic on Metal, with a limited input domain.

## CuPy callers

Static import analysis of 169 real Python files moved from [30](../../evidence/field/imports-before.json) to [37](../../evidence/field/imports.json) eligible for adaptation. The other 132 still use APIs or import forms outside the static adapter. Eligibility says nothing about whether a whole script will run.

[Five caller tests](../../evidence/field/callers.json) execute reviewed source slices from four projects. They cover Savant NMS, a cellular filter, VisionEdge preprocessing and overlays, and two sparse updates with external scores. Savant's CPU sibling uses a strict threshold where its CUDA implementation includes equality. The source being tested determines the reference. The array adapter now covers more indexing, padding, reductions and sorting. Negative-step slices materialize copies, support for wide unsigned values is limited, and some indexing uses explicit host checks. In 129,000 development checks, 43 FP16 sum comparisons differed from NumPy's strided reduction order. The harness also checks those sums against a double-accumulated result rounded to half.

The [original CuPy milestone](../cupy/RESTORED.md) remains at **192/200 literal builds and 199/200 with caller context**. Entry 5 needs missing device code and uses a variadic device function. Entry 104 can read before the input on certain launches. The experimental 200/200 run edits those sources. Its result stays separate.


### Single-column regression

The [initial runtime](../../evidence/field/validation.json) passed the two standard sizes but the longer CuPy sweep found valid launches rejected in reserve entry 66. This Darknet kernel splits and accumulates rows into two optional outputs. With the first width equal to one, constant folding could merge pointers from different allocations. Direct launches retained dynamic integer dimensions and avoided the problem.

The [fix](../../metalport/compiler/specialize.py) retries failed lowering with dynamic integer parameters while keeping boolean selectors and buffer presence fixed. The compiler repeats all pointer proofs before dispatch. This retry occurs before any launch or write. The [new test](../../tests/test_field.py) reproduced the rejection on the earlier wheel.

The [boundary sweep](../../evidence/field/splits.json) covers all 6,715 shapes with at least one extent equal to one in the range of 1–25 rows, 1–71 left columns and 1–53 right columns. Both outputs together, left alone and right alone passed 20,145 exact comparisons. All 6,644 truncated buffers with at least one remaining element were rejected without writes. The [final wheel](../../evidence/field/fix.json) also passed 51,600 [CuPy array checks](../../evidence/field/arrays.json), including ten FP16 sums where the NumPy control differed from the higher precision reference.

## Triton reductions

We added [200 persistent reductions](reductions.json) from 200 repositories, [57 more](reserve-reductions.json) from 36 repositories, and [67 looped reductions](loops.json) from 52 repositories. All 324 bodies are distinct. These are non-synthetic KernelBook entries within a [restricted grammar](reductions.py). Each has one store, a sum reduction and bounded extents.

| Workload | Published revision | Updated runtime |
| --- | ---: | ---: |
| Persistent, 1 row and 1 warp | [159/200](../../evidence/field/per1-before.json) | [200/200](../../evidence/field/per1.json) |
| Persistent, 4 rows and 4 warps | [136/200](../../evidence/field/per4-before.json) | [200/200](../../evidence/field/per4.json) |
| Reserve, 4 rows and 4 warps | [28/57](../../evidence/field/reserve-before.json) | [57/57](../../evidence/field/reserve.json) |
| Looped, 1 row and 128 reduction elements per tile | [0/67](../../evidence/field/loop128-before.json) | [67/67](../../evidence/field/loop128.json) |

All 200 persistent entries also passed at row/warp combinations 8/2, 16/4, 4/8, 1/16 and 8/32. The looped entries passed with 32, 64, 128 and 256 reduction elements at 1, 2, 4 and 8 warps respectively. Each launch checks storage offsets, guards and unchanged inputs.

A development run found one rounding error in persistent entry 31 at seed 732631. The tie at 200.5 revealed that the NVIDIA nearest-integer operation needed ties-to-even. The corrected lowering passed 512,000 checks across four schedules. [Development results](../../evidence/field/development.json) record the runtime hashes separately.

The [export worker](export_reductions.py) uses a pinned Triton wheel in a network-disabled container. It targets SM89 and maps the reviewed max2 helper to tl.max. The [CPU oracle](reduction_oracle.py) interprets a restricted syntax tree. Numerical agreement covers these inputs and exported LLVM operations. NVIDIA's final PTX can make different contraction choices. General Triton JIT execution and target-specific code remain open.

## Extensions

The [fixed 200-entry KernelBench panel](../frontier/README.md) moved from [185/200](../../evidence/field/extensions-before.json) to [200/200](../../evidence/field/extensions.json) measured through the wrappers on two input sizes. The larger stress run also calls the secondary cosine loss export in entry 36. This adds a function to the same source file, with no increase in the model count.

The [boundary tests](../../evidence/field/extension-edges.json) separate safe rejection, source compatibility and agreement with the intended PyTorch operation.

- Entry 29 rejects a truncated vector access. Entry 59 rejects overlapping writes for odd pooling dimensions.
- Entry 42 computes different statistics and entry 80 leaves explicit output padding at zero. Both match their CUDA source on the recorded fixtures. Neither is equivalent to the corresponding PyTorch operation over all shapes.
- The [original boundary cases](../../evidence/field/boundaries.json) remain available. Arbitrary host builds, external libraries and unreviewed C++ object lifetimes remain open.

## Local ranks

[Reduced DeepSeek-V3 runs](../../evidence/field/ranks.json) use pinned upstream model code and seeded random weights. The larger configuration has **53,806,592 parameters** and eight layers. Two- and four-process tests ran on **one physical GPU** with explicit host staging through Gloo. Each rank uses a different partition. These results measure correctness, without establishing multi-GPU speed or NCCL compatibility.

- Each of four configurations matched all 420 five-token prompt batches. Maximum relative logit error was under 0.000003. Each pair of rank counts shared prompts. The sigmoid router used absorbed attention and the softmax router used the naive path.
- The two softmax runs each exercised 24,001 valid collective calls. Each sigmoid run exercised 32,001. Twenty invalid calls per configuration were rejected. Checks include uneven and empty all-to-all splits, mixed integer and floating types, mismatched operations and recovery.
- A separate 30,885,248-parameter configuration has a known near tie. Prompt 81 at seed 316000 selected a different expert group at layer 6. The two- and four-rank results both matched all five tokens but missed the 0.0001 relative logit threshold at about 0.000549. We retain both failures. Full pretrained DeepSeek-V3 and independent accelerators are untested.

## Attention

The [paired runs](../../evidence/field/attention-pairs.json) use the same 41,142 configurations for each comparison. They cover grouped heads, masks, causal alignment, noncontiguous inputs, eight score transforms and first derivatives.

| CPU reference | Before | After |
| --- | ---: | ---: |
| Eager FP32 score calculation | 69 mismatches | 68 mismatches |
| FP64 dot product, scale and bias, then one FP32 rounding | 14 mismatches | 0 mismatches |

All 68 remaining differences against eager FP32 were gradient comparisons. On those inputs, recomputing scores on CPU changed at least one visible derivative decision at a ReLU or clamp boundary. This explains why a small score difference can have a large gradient effect. The higher precision control tests the intended score calculation. It does not establish identical behavior to eager FP32 at those boundaries.

The [test](gradients.py) checks both the normalized output and auxiliary statistics. Statistics use absolute and relative tolerances of 0.00004. Output and derivative comparisons require either relative norm error or maximum absolute error below 0.00005 for FP32, 0.002 for FP16 and 0.012 for BF16. These tests do not cover every attention kernel or higher-order differentiation.

## Performance and model checks

The [community benchmark](../../evidence/field/m5.md) used the same M5 for native MPS and MetalPort. FP16 grouped attention took 0.259, 0.421 and 0.558 ms versus 1.385, 1.449 and 8.614 ms respectively. Dense FP32 attention took 1.557 ms versus 2.805 ms. Convolution and feed-forward timings were essentially tied. These are operator measurements. They do not predict a model-wide speedup.

The [shader cache test](reuse.py) alternated source-only A, live A, live B and source-only B in separate processes. Repeating the 400-kernel working set reduced warm shader misses from 399 to zero. The two warm medians were [628](../../evidence/field/sourceA.json) and [624](../../evidence/field/sourceB.json) ms with the source cache, then [593](../../evidence/field/liveA.json) and [606](../../evidence/field/liveB.json) ms with live functions. The 24-kernel control was approximately 42.5 ms in both modes. These totals include the harness and CPU comparisons.

On the final wheel we repeated the comparison with the first previously rejected seed, 2340393. With 21 warm passes each, the source cache took [633](../../evidence/field/retry-sourceA.json) and [632](../../evidence/field/retry-sourceB.json) ms versus [609](../../evidence/field/retry-liveA.json) and [602](../../evidence/field/retry-liveB.json) ms for live reuse. This saved about 4% of the measured time. The one-column case passed on both paths.

[FastWan](../../evidence/field/m5.json) rendered 81 frames at 832 × 480 in 88.91 seconds, including 74.22 seconds denoising. The MP4 hash matched the [earlier render](../../evidence/restore/m5.json). [Qwen](../../evidence/field/generate.json) preserved the recorded logit digest and all 32 generated tokens in both reserve and packed paths. These measurements use runtime 7d6752137b.

A [separate run on the final runtime](../../evidence/field/recheck.md) took 90.10 seconds for FastWan with 73.89 seconds denoising and reproduced the same MP4 hash. Both Qwen generation modes again matched the saved tokens and logit hash. The final M5 medians were 1.75× native MPS for dense attention and 3.47× to 15.70× for grouped attention. The README and comparison tool use this later run so the reference matches the installed code.


## Which revision ran each test?

- The original baseline is commit `adfaebe`. The broader changes are in `095bdbf`, with runtime hash `7d6752137b`. The nullable specialization fix is in `9753ad5`, with runtime hash `e5853082ea`. All use the same package version. Use the hashes for comparisons.
- [Original regression run](../../evidence/field/regression.json) and [fixed runtime comparison](../../evidence/field/fix.json) record the checks for each build. The final source checkout and installed wheel both passed 768 unit tests and produced identical results on the 400-case compatibility suite. The fixed runtime matched the earlier pass and rejection decisions on the extended suites. Minor variations in FP32 atomic accumulation are recorded in the comparison. We also reran 20 classifier and 20 decoder configurations plus 20 distributed prompt batches, 200 collectives and peer-loss recovery per placement on the final wheel. Both source and dynamic placement passed.
- [Replay summary](../../evidence/field/replay.json) records the quick replay on the fixed wheel. [Stress results](../../evidence/field/stress.json) retain the earlier failure seeds, separate runtime hashes, and actual counts for time-limited runs. The stress tests share a GPU and their elapsed times are unsuitable for performance comparisons.

## Reproduce

Run commands from the repository root. To inspect the saved results offline with Python 3.11 or later, use `python3 -B -m benchmarks.field.verify`. The audit checks both the passing results and known failures. It cannot substitute for rerunning on a GPU.

### Run 200 real kernels on your Mac

Use a native Apple silicon Python environment with the Apple Clang CUDA frontend available. The tested setup used Python 3.13. Read the [upstream file list](files.json) before downloading. Source availability and licenses belong to the upstream projects.

```sh
python -m pip install 'torch==2.9.1' 'numpy==2.2.6' 'llvmlite==0.48.0' '.[compiler,cuda-source]'
python -m benchmarks.field.replay --fetch
```

The runner fetches missing pinned sources, verifies their hashes, builds Metal kernels and checks direct and CuPy launches in separate processes. It disables implicit fallback. It saves a new directory under `outputs/field/replays/` for each run. Share `summary.json` and the per-path JSON files if anything fails. A kernel must pass both input sizes and any extra branches to count. Add `--both` to run the reserve panel too. Omit `--fetch` after populating the cache for an offline replay. For performance numbers, use the [community benchmark](../community/README.md).

### Audit selection and reproduce secondary tests

The following commands are independent of the quick replay. They download more sources. Start with a fresh output folder. The full stress runs can take hours.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
out=outputs/field/local
mkdir -p "$out"
python -m benchmarks.field.inventory --fetch --nvrtc evidence/field/discovery.json
python -m benchmarks.field.sparse --fetch --full
python -m benchmarks.field.sparse --full "$out/sparse-build.json"
python -m benchmarks.field.sparse_checks "$out/sparse.json" --count 8192 --seed 3230000
python -m benchmarks.field.precision "$out/precision.json" --seed 4310000 --count 20000
python -m benchmarks.field.arrays "$out/arrays.json" --seed 4340000 --count 2800
python -m benchmarks.field.strides "$out/strides.json" --count 8100 --seed 866000
python -m benchmarks.field.splits "$out/splits.json"
python -m benchmarks.field.guards "$out/direct-guards.json"
python -m benchmarks.field.guards "$out/cupy-guards.json" --cupy
python -m benchmarks.field.promote "$out/double.json" --count 512 --seed 854000
python -m benchmarks.field.promote "$out/integer.json" --moves --count 2048 --seed 851000
python -m benchmarks.field.reuse "$out/source.json" --passes 21 --seed 2340393 --source-only
python -m benchmarks.field.reuse "$out/live.json" --passes 21 --seed 2340393
python -m benchmarks.field.stress "$out/direct.jsonl" --both --seed 2340000 --count 2400
python -m benchmarks.field.stress "$out/cupy.jsonl" --both --cupy --seed 2340000 --count 2400
```

To recompile the discovery pool with NVRTC, install Docker with Linux amd64 emulation and use the [pinned image](../compatibility/README.md#reproduce-on-apple-silicon). These commands run the compiler without a network connection inside the container. Only the wheel and image preparation require network access after populating the cache.

```sh
python -m pip download --only-binary=:all: --no-deps --platform manylinux2014_x86_64 --dest .cache/nvrtc-wheels 'nvidia-cuda-nvrtc-cu12==12.6.77'
python -m benchmarks.field.nvrtc "$out/discovery.json" --discovery .cache/field/pool.json
python -m benchmarks.field.inventory --nvrtc "$out/discovery.json"
python -m benchmarks.field.templates --prepare
python -m benchmarks.field.nvrtc "$out/nv-types.json" --discovery .cache/field/types.json
python -m benchmarks.field.templates "$out/nv-types.json" "$out/types.json"
```

For reductions, complete the [Triton prerequisites](../compatibility/README.md#reproduce-on-apple-silicon) first. Export all schedules below before using `verify --sources`. That audit also needs the full inventory and sparse header cache from the previous commands.

```sh
python -m benchmarks.field.reductions
for pair in 1-1 4-4 8-2 16-4 4-8 1-16 8-32
do
  python -m benchmarks.field.export_reductions --block "${pair%-*}" --warps "${pair#*-}"
  python -m benchmarks.field.reduction_run "$out/per-$pair.json" --block "${pair%-*}" --warps "${pair#*-}" --count 3
done
python -m benchmarks.field.export_reductions --suite reserve-reductions --block 4 --warps 4
python -m benchmarks.field.reduction_run "$out/reserve-red.json" --suite reserve-reductions --block 4 --warps 4 --count 2 --seed 517000
for pair in 32-1 64-2 128-4 256-8
do
  python -m benchmarks.field.export_reductions --suite loops --rblock "${pair%-*}" --warps "${pair#*-}"
  python -m benchmarks.field.reduction_run "$out/loops-$pair.json" --suite loops --rblock "${pair%-*}" --warps "${pair#*-}" --count 2 --seed 517000
done
python -m benchmarks.field.verify --sources
```

Populate the [CuPy](../cupy/README.md) and [extended suite](../frontier/README.md) caches before running the additional application tests. The rank tests execute reviewed upstream Python. The long tests open new trace files exclusively. Use a fresh output directory for another run.

```sh
python -m benchmarks.field.callers "$out/callers.json" --count 120 --seed 960000
python -m benchmarks.field.interfaces "$out/extensions.json" U03 --extended --count 2 --seed 410000
python -m benchmarks.field.interfaces "$out/rectangular.json" U03 --extended --rectangular --all-exports --count 3200 --seed 980000
python -m benchmarks.field.interfaces "$out/pointwise.json" U02 --count 2400 --seed 990000
python -m benchmarks.field.gradients "$out/decode.jsonl" --large --decode --extended --precise-scores --count 32000 --seed 2750000
python -m benchmarks.field.gradients "$out/wide.jsonl" --large --wide --extended --precise-scores --count 10000 --seed 4700000
export GLOO_SOCKET_IFNAME=lo0
python -m benchmarks.field.ranks "$out/direct4" --world 4 --seed 419000 --mode dynamic --dim 512 --layers 8 --count 420 --collectives 4000
python -m benchmarks.field.ranks "$out/soft2" --world 2 --seed 415000 --mode dynamic --dim 512 --layers 8 --count 420 --collectives 3000 --attention naive --router softmax
```

To reproduce the known routing mismatch, run `python -m benchmarks.field.ranks "$out/tie4" --world 4 --seed 316000 --mode dynamic --dim 384 --layers 8 --count 1 --offset 81 --collectives 16 --trace`. Inspect the logit error and gate trace as well as the tokens.
