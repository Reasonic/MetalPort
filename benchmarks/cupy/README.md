# CuPy on one Apple M5

**[Latest M5 results](../cupy/RESTORED.md)** · U01 and U03 reached 200/200. CuPy reached 199/200 with caller inputs. The original run at `47efe37` follows.

[Checklist](../../CHECKLIST.md#seven-partial-items) · [All seven benchmarks](../frontier/README.md)

**U04-A passes for reviewed inference kernels. U04-B is open.** MetalPort built 138 of 200 CuPy entry points. It also ran 21 of those kernels at two sizes and completed 20 classifier pipelines across two upstream projects. U04-C covers the broader NVIDIA runtime and binary compatibility. MetalPort still needs source.

| Test | Previous build | Current M5 |
| --- | ---: | ---: |
| RawKernel through Metal pipeline creation | [68/200](../../evidence/cupy/before.json) | [138/200](../../evidence/cupy/kernels.json) |
| Reviewed launches matching CPU | [14/42](../../evidence/cupy/before-num.json) | [42/42](../../evidence/cupy/numerical.json) · [installed wheel](../../evidence/cupy/wheel-numerical.json) |
| Complete forward passes matching CPU | [14/20](../../evidence/cupy/before-models.json) in source mode | [20/20 source](../../evidence/cupy/models-source.json) · [20/20 dynamic](../../evidence/cupy/models-dynamic.json) |

## What was sampled

The [locked manifest](kernels.json) contains 200 unique entry points in 196 source texts across 161 public repositories. We froze it before measuring the old wheel and kept all failures. The [selection code](lock.py) orders 830 previously discovered candidates by a seeded hash, gives new repositories priority, removes duplicate bodies and excludes the previous 50 projects. It requires a pointer and a thread index, skips paths suggesting examples or tests, and excludes signatures containing `double`. Double arithmetic can still occur inside the body.

This is a source sample from an existing discovery pool. It was selected independently of compiler results, without an external evaluator. The benchmark does not estimate success across all of GitHub. The complete networks come from two previously tested projects and use different inputs from the source sample.

## What each test proves

1. [Build](run.py) verifies file and literal hashes, extracts the entry and requires the compiler's Metal build counter. It never runs the enclosing host script. A source may rely on headers, macros or parameters supplied elsewhere. The build count includes successes from 114 repositories. Each result records its zero-based manifest index and first error.
2. [Numerics](numerical.py) uses reviewed buffer layouts, launch dimensions and independent CPU calculations. The 21 entries cover masks, indexing, scatter, sparse products, reductions, sorting, bit packing, complex multiplication and a complex FIR filter. Both sizes must match, including unchanged inputs. Floating outputs use absolute and relative tolerances of 0.00003. Integers and flags must match exactly. These fixtures were developed while investigating the compiler and are a regression set. The remaining 117 successful builds have no numerical result in this test.
3. [Models](models.py) runs 16 SpikingJelly networks and four SAN configurations. The former cover ParametricLIF ResNet, ResNeXt and Wide ResNet, QIF SEW networks and EIF VGG. SAN crosses two attention variants with two block layouts. Each run requires real Metal compiler launches, matching logits and identical top classes. Spiking neurons also compare voltage histories. Tolerances are 0.0001 absolute and relative. The CPU control uses SpikingJelly's torch backend or independent SAN operators. The MPS application keeps its original CuPy calls. Inputs and weights are seeded, with nonzero biases to exercise spiking paths. These tests measure inference correctness on small inputs. Pretrained accuracy and training remain untested.

## Compiler changes and remaining work

The compiler can now carry typed owners through dictionary-based argument packing, lower checked integer tables, handle aligned vector and complex pairs, and share 64-bit values between lanes. Pure 64-bit sums and XOR use two 32-bit atomics. A counter that returns its previous value accepts unit increments and rejects a low-word wrap. The launcher discards staged writes on failure. Bounded high/low arithmetic preserves extra precision for widened FP32 expressions. It cannot store general FP64 tensors.

**62 entries remain open.** Eleven first fail directive checks. Seven more have unknown, unresolved or cross-allocation pointer origins. Four conflict on element access and two mix atomic and plain operations. Other first failures include double precision, warp synchronization, texture objects, missing caller definitions and resource limits. See [every error](../../evidence/cupy/kernels.json). A successful parser fix can expose another issue in the same kernel. External headers and pointer tables need explicit input contracts before execution.

## Run the CuPy track

Use the [environment instructions](../frontier/README.md#reproduce-on-apple-silicon) from the repository root. Fetching the manifests downloads pinned third-party source. Review it before running the classifier harness, which imports upstream Python.

```sh
export PYTHONPATH="$PWD" PYTORCH_ENABLE_MPS_FALLBACK=0
python -m benchmarks.cupy.run --fetch outputs/local/kernels.json
python -m benchmarks.cupy.numerical outputs/local/numerical.json
python -m validation.round174.fetch
python -m validation.round204.fetch
for mode in source dynamic
do
  python -m benchmarks.cupy.models "outputs/local/models-$mode.json" --mode "$mode"
done
```

Use the committed manifest to replay this selection. Rebuilding it with `lock.py` requires the original discovery cache. The cache and third-party code are excluded from Git.
