# Extended compatibility on Apple M5

[New CuPy results](../cupy/RESTORED.md) cover the 37 rejections from this run at `90259a3`.

[Checklist](../../CHECKLIST.md#seven-partial-items) · [Previous benchmark and setup](README.md) · [CuPy corpus](../cupy/README.md) · [M5 timings](../../evidence/nextB/m5.md)

**Two more B milestones passed.** The compiler built all 200 CUDA entries and resolved all 200 extension export sets. CuPy improved by 25 builds. The three tests use the same locked inputs as [47efe37](https://github.com/Reasonic/MetalPort/commit/47efe3706f02af7fe2783bb9278126f2a98ec041). Every previously passing entry still passed. The 200 extension solutions are generated KernelBench submissions. Device and wrapper tests share those submissions.

| Milestone | Previous | Current | Required execution checks |
| --- | ---: | ---: | --- |
| U01-B · CUDA device functions | [183](../../evidence/frontier/U01.json) | [200/200](../../evidence/nextB/U01.json) | [40/40](../../evidence/nextB/wrappers.json) shared wrapper runs |
| U03-B · CUDA extensions | [152](../../evidence/nextB/control-U03.json) | [200/200](../../evidence/nextB/U03.json) | Same 40/40 |
| U04-B · CuPy RawKernel | [138](../../evidence/cupy/kernels.json) | [163/200](../../evidence/nextB/kernels.json) | [42/42](../../evidence/nextB/numerical.json) plus 20/20 classifier runs in both [source](../../evidence/nextB/models-source.json) and [dynamic](../../evidence/nextB/models-dynamic.json) placement |

## What changed

- U01 isolates a named device function and creates a real Metal pipeline. Eight isolated single-type templates now instantiate as FP32. Other changes cover declaration headers, device helpers and checked reductions. The result covers the tested specialization only.
- U03 calls `load_inline` and checks every requested export. The compiler now handles more shape and stride operations, optional tensors, reductions, tuple bindings, scalar copies and allocation initialization. Case 139 used a generated module label. The [loader](fetch.py) uses a stable digest for that label while keeping the CUDA, C++, flags and export names. With the same loader, [the prior wheel](../../evidence/nextB/control-U03.json) still failed case 139 on device conversion and retained the same 152 passes as [before](../../evidence/frontier/U03.json).
- U04 validates real Metal builds for both sides of supported FP16/FP32 selectors. Additional changes cover vector math, guarded pointer selection, byte stores, private arrays, shared half storage, control flow and device assertions. Runtime buffer type and size checks remain active. Compiler limits still apply to dynamic shared memory and large functions.

## Execution and limits

Build and export counts alone do not establish numerical correctness. For the reviewed executions we compared the M5 with PyTorch CPU references and checked compiled dispatch. We ran these additional profiles separately from the original acceptance tests.

| Extra coverage | Result |
| --- | --- |
| 24 formerly unresolved wrappers at two sizes | [48/48](../../evidence/nextB/hosts.json) |
| Leaky ReLU and ELU backward in FP16 and FP32, RGBA shading and rotation voting at two sizes | [12/12](../../evidence/nextB/extra.json) |
| Pairwise distances and time-of-flight emission with explicit caller definitions at two sizes | [4/4](../../evidence/nextB/context.json) |

The largest absolute errors were 8.59e-6 or less across the 88 wrapper runs, 4.77e-7 or less across the 54 raw CuPy runs and 3.82e-6 or less across the four configured runs.

[Two boundary probes](../../evidence/nextB/boundaries.json) show why the execution scope matters.

- **Wrapper 0** matches transposed convolution at unit stride. At stride two, its original integer division repeats rows without checking divisibility. A 1×1 filter over three ones produces `[1,1,1,1,1]` on Metal, consistent with the source indexing. PyTorch expects `[1,0,1,0,1]`. Wrapper 152 separately passed its tested non-unit stride.
- **Wrapper 26** passes on a single block. It reads a global norm after a block-level barrier. With 257 elements it needs two blocks and MetalPort rejects the launch. The current error reports a generic bounds failure. No grid-wide synchronization is assumed.

## The 37 open CuPy entries

These are zero-based IDs in the [locked manifest](../cupy/kernels.json). Each appears once, grouped by the first issue to address. The [raw results](../../evidence/nextB/kernels.json) preserve each compiler diagnostic.

| Count | IDs | Remaining work |
| ---: | --- | --- |
| 7 | 13, 33, 60, 72, 98, 168, 183 | Supply caller-generated tables, substitutions, external header or launch definitions |
| 2 | 5, 104 | Resolve placeholder device functions or invalid fixed-size extern shared declarations |
| 6 | 2, 6, 20, 136, 166, 180 | Bind indirect device addresses and pointer tables to checked allocations |
| 9 | 0, 7, 30, 64, 73, 84, 141, 172, 187 | Support wider arithmetic, double buffers or complex-number APIs |
| 6 | 50, 70, 152, 154, 179, 188 | Implement required atomic widths, fences or safe interthread ordering |
| 4 | 18, 56, 105, 177 | Cooperative groups, texture objects and device RNG |
| 3 | 11, 125, 163 | Additional shared types, packed private aggregates, multi-source pointers and compiler resource limits |

The literal-only runner cannot infer a unique program for every entry. For example, 33 contains `@READERS@`, `@S@` and `@BATCH@`. Entries 13 and 168 require a generated table of 1,820 masks. Entry 98 can use different element types and sizes. Entry 183 needs the caller's bin count. [The configured probe](../cupy/context_checks.py) passes the options explicitly to `RawKernel` for 98 and 183. Both IDs remain failures in the original sweep. A broader benchmark should pin the missing inputs and compare the old and new compilers under those same conditions.

## Reproduce and audit

Use the [Apple silicon setup and original commands](README.md#reproduce-on-apple-silicon) for the locked runs. After fetching the fixtures, run the additional controls from the repository root.

```sh
export PYTHONPATH="$PWD" PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
out=outputs/local
python -m benchmarks.frontier.host_checks "$out/hosts.json"
python -m benchmarks.frontier.boundaries "$out/boundaries.json"
python -m benchmarks.cupy.extra_checks "$out/extra.json"
python -m benchmarks.cupy.context_checks "$out/context.json"
```

The [validation record](../../evidence/nextB/validation.json) covers checkout and installed-wheel unit tests. Both passed [400 compatibility checks](../../evidence/nextB/compatibility.json). The [Qwen control](../../evidence/nextB/generate.json) retained the same 32 tokens and logits hash in both modes. The [81-frame FastWan control](../../evidence/nextB/m5.json) retained the prior MP4 hash.

Run `python3 -m benchmarks.frontier.verify --latest` for an offline audit of the stored results. It also checks all other B milestones, the previous pass sets and checkout versus wheel agreement for the numerical probes.
