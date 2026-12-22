# MetalPort 0.33 · Automatic PyTorch inference on Apple silicon

MetalPort redirects common single-GPU CUDA device requests and selected imports in trusted Python inference scripts. It uses local rules and PyTorch. Execution requires no LLM, API key, conversion service or Internet connection once the needed packages and weights are present.

See the [compatibility checklist](CHECKLIST.md) for current coverage, the [validation report](PERFORMANCE.md) for measured results and the [original six-model study](REAL_MODELS.md) for the first set of scripts.

## Attention and compiler changes in the 0.33 development build

[Returned attention probabilities and cache updates](benchmarks/field/VISIBLE.md) passed on eight more model backbones and 42 focused checks. Use `mutable_inputs=(1,)` to opt the second argument into staged state updates during dynamic replay. FP32 attention can return probabilities alongside its value product.

[Dynamic routing and attention](benchmarks/field/ROUTED.md) now work together for selected top-k retrieval graphs. The FP32 kernel fuses softmax, value lookup and accumulation for up to 128 selected keys. MPS replay supports additional layouts through rank six and checks derived gather, index-select and embedding indices before reading the table. General GPU capture and arbitrary fused kernels remain open.

A [second panel of 50 cases](benchmarks/field/REVIEW.md) passed on PyTorch 2.9.1 and 2.14.0. Fixed ATen replay now supports paired results such as top-k values and indices. Exported attention fuses ten more score forms. The compiler handles additional Triton constants, CUDA math, PTX bit instructions and extension methods. CuPy masks stay on device. Explicitly staged Gloo supports signed integer bitwise reductions.

The earlier [50 targeted compatibility checks](benchmarks/field/PORTFOLIO.md) now pass on both tested PyTorch versions. They include 14 ATen replay operations, 12 CuPy array operations, eight fused score modifiers with gradients, six CUDA math functions, six PTX instructions and four regression tests. Seven pretrained torchvision models also passed full fixed-shape ATen replay. The report describes the version-specific dense attention route and FP8 rounding behavior.

The [eight partially supported areas](CHECKLIST.md#partial-items) now separate working features, larger tests on one Mac and remaining limits. The [field tests](benchmarks/field/README.md) check two additional 200-kernel panels, Triton reductions, extension wrappers and distributed inference on one M5. The [CuPy follow-up](benchmarks/cupy/RESTORED.md) covers 199 builds with caller inputs. The [extended results](benchmarks/frontier/NEXT.md) distinguish building a kernel from running a model and checking its output.

Use [compiler mode](GUIDE.md#experimental-compiler) on MPS. Automatic CPU fallback was disabled for the [model and kernel tests](validation/round134/README.md).

- **Transformers** · The FlashAttention 2 adapter compiles supported four-argument mask functions using logical query positions and KV offsets. It handles composed boolean predicates, sliding windows, score soft caps and one sink logit per query head. Tests used 4.57.3 in inference mode. Dropout, requests for attention weights and untraceable functions remain unsupported.
- **Compiled attention** · The FX path accepts rank-four tensors ordered by batch, head, token and feature. Query and key lengths can reach 32,768 and feature widths can reach 1,024 within indexing and memory limits. The Transformer adapter chunks long queries. Indexed floating-point score tables support [first derivatives](benchmarks/field/DECODE.md#learned-attention-scores). The compiled path now supports [selected Hessian-vector products](benchmarks/field/CONTINUITY.md). Arbitrary source kernels and general higher derivatives remain open.
- **FlashAttention cache** · Use batch, token, head and feature order for queries. For paged caches the first two cache axes are page and slot. Strided appends and separate K and V planes in one allocation work with either value of `return_softmax_lse`. Shared planes must have matching shapes, dtypes and strides with provably disjoint addresses. Unsafe overlaps are rejected before writes. Independent contiguous buffers retain their existing output-only path. Left padding in the cache, explicit split counts and simultaneous page tables and batch remapping remain unsupported.
- **CUDA and PyTorch extensions** · Typed byte buffers include bool, int8 and uint8. Host wrappers are still restricted to the compiler's checked operations. The LLVM backend can lower fixed-width register vectors with 4, 8 and 16 lanes, including selected permutations and loop-carried values.
- **Triton and CuPy** · The compiler supports larger scalar argument lists and the tested normalization reductions. The CuPy bridge preserves tensor ownership for recognized direct `data_ptr()` arguments and verifies current-stream wrappers. External CUDA addresses, arbitrary streams and general PTX remain unsupported.

### Local CUDA extension packages

For a missing module, MetalPort checks local `CUDAExtension` declarations under the project root. Python packages can use relative imports, qualified imports, or an explicit `package_dir` mapping. A real module found by the import system takes precedence. MetalPort reads the build declarations without running `setup.py`. It still executes the model's Python code, so use a trusted repository.

- [DirectVoxGO](validation/round204/README.md) uses separate host and CUDA files. The compiler can link wrappers with top-level scalar const differences, apply checked FP32 compound assignments, and evaluate finite scalar powers and square roots. The indexed adapter also supports sorted one-dimensional int64 segment IDs for FP32 sums.
- [SpikingJelly](validation/round204/README.md) exercises guarded CuPy imports, typed argument packers, read-only integer references and direct loads from one of two global buffers. The compiler keeps precise math for the single `-use_fast_math` hint. It rejects stores through pointers with an ambiguous destination. CUDA driver pointers and arbitrary stream handles remain unsupported.
- The [Swin window tests](validation/round174/README.md#swin-window-merge) cover local tensors allocated inside branches with `torch::dtype(...).device(torch::kCUDA)`, cached scalar reads and explicit backward entry points. An allocation requesting gradients is accepted only inside inference mode. General training remains outside this path.
- The [extension checks](validation/round144/README.md) cover chained `py::class_` bindings with one typed constructor, direct field copies and const tensor methods. A session owns each returned object. It retains MPS tensors until replacement or teardown. A [typed setter](tests/test_round204.py) can assign each argument directly to a distinct field of the same type. All fields are validated before replacement. Computed mutations, custom destructors, inheritance, native resources and full Python class identity remain outside this subset.
- For optional tensor arguments, the compiler can specialize a kernel on pointer presence and signed 32-bit scalar values. It accepts a missing buffer only when optimization removes every use. The [Stable DreamFusion tests](validation/round144/harmonics.py) cover both paths.
- [Mixed pybind packages and single-file CUDA builds](validation/round139/README.md) can use a device-selected extension constructor with a one-level source glob, or a CUDA file supplying its own bindings. The mixed loader resolves each direct tensor function to a unique provider without invoking registration code. Arbitrary build generators and external libraries remain unsupported.
- The [JIT encoder and interpolation tests](validation/round139/README.md) cover unsigned launch constants, packed lengths for crowded signatures and CuPy wrappers with inline current-stream tuples. The compiler ignores only recognized SDK search hints for self-contained source. Null arguments require proof that no LLVM instruction uses the pointer.
- [InternImage, FlowNet2 and deformable attention](validation/round138/README.md#extension-coverage) exercise helpers returning lists of extensions, simple local globs and imports inside a top-level try block. The loader accepts `.cc` and `.cpp` host units. A literal distribution version can be read from the same local build after loading its extension if installed metadata is absent.
- Counted host loops start at zero, compare an integer counter to an exclusive upper bound and increment by one. The interpreter permits up to 1,024 iterations across the call. It checks outer-axis selections and pointer displacements against initialized contiguous buffers. Four-lane size and stride metadata use signed 32-bit inputs widened to read-only 64-bit lanes.
- The [build reader](metalport/compiler/build_factory.py) can follow a local function with literal arguments, a CUDA availability check, local lists, macro definitions and separate host and device flags. It selects the CUDA sources even on a Mac. The [path reader](metalport/compiler/build_paths.py) also handles source globs and a bounded recursive `os.walk` comprehension over C++ and CUDA files. Linked paths, ambiguous declarations, custom build commands and external libraries are outside this path.
- The [host interpreter](metalport/compiler/extension.py) supports checked int32 scratch allocations, whole-buffer initialization with zero or minus one, release and reuse across launches. A second plane records initialized elements for partially written scratch buffers. An invalid read, leak or duplicate free rejects the call before it commits caller outputs. Contiguous FP32 and int32 `PackedTensorAccessor32` arguments carry explicit dimensions and strides for ranks 1 through 8. Only constant axes are supported.
- The [synchronization pass](metalport/compiler/shared.py) adds a checked rendezvous before a synchronized loop reuses a tile and at qualifying joins after conditional shared writes. Divergent barriers, conflicting accesses and uninitialized reads can still fail. The [RAFT edge-tile test](validation/round137/README.md#raft) illustrates why a successful import does not guarantee every shape.
- [Pointcept](validation/round137/README.md#pointcept) loaded all 16 exports from 19 source files and ran three classifier variants. [More examples](validation/round137/README.md#other-extensions) cover relative package imports and multi-launch wrappers from five detection projects.

The [PointNet++ and OpenPCDet tests](validation/round136/README.md#extension-coverage) exercise all nine exports in each extension. The host interpreter handles single-pass check macros, the active CUDA stream mapped to the session queue, initialized scratch tensors and explicit contiguous copies. It rejects strided raw pointers. The [kernel tests](validation/round136/README.md#triton-and-cupy) cover typed scalar and tensor launches, launch bounds, and a restricted Triton configuration factory. The [Transformers tests](validation/round136/README.md#transformers-attention) cover dense four-dimensional masks and grouped query attention with cached decoding.

The [project linker](metalport/compiler/project.py) supports up to 24 files including up to twelve CUDA units, with a combined expanded source limit of 512 KiB. Host calls resolve by mangled symbol and signature. Leading parent references in quoted includes must stay inside a declared host source directory. The checked subset supports pointer forwarding, integer status returns, legacy typed tensor data access and simple switch dispatch without fallthrough. Failed launches raise before committing staged caller buffers. See the [13-source example](validation/round135/README.md).

## Attention and compiler updates in v0.32

- [Compiled attention](GUIDE.md#train-a-custom-attention-layer) supports first derivatives of the output, log-sum-exp and [maximum score](benchmarks/field/DECODE.md#maximum-score-gradients) with respect to Q, K, V, an additive mask and indexed floating-point score tables. The forward and backward passes share the same traced visibility and score functions. Selected graphs also support second derivatives through Q, K, V, floating-point biases and learned score tables. Third derivatives, gradients through discrete routing and differentiating cache mutations remain unsupported.
- The compiled FlashAttention cache path with `return_softmax_lse=True` checks writable strides and independent storage before a paged or dense append. Sliced feature axes can require contiguous copies. Overlapping or shared writable pages are rejected.
- CUDA source can use `__popcll`, `__clzll`, `__ffsll` and `__brevll`. The Triton backend handles additional checked global memory transfers at 16, 32 and 64 bits. [Ten fresh exports](validation/round133/README.md) exercise these transfers.
- Extension projects can include quoted headers below the including directory and query tensor rank and stride for contiguous inputs. Traversal, symlinks, unsupported types and out-of-range dimensions are rejected.
- [Textual PTX](benchmarks/field/PTX.md) · In compiler mode, CuPy `RawModule(path="kernel.ptx")` accepts up to 64 independent entries from an ASCII file up to 128 KiB. The M5 ran all 400 NVRTC outputs in the fixed panel, including vector transfers, barriers, shared storage and scratch arrays. Results use CPU references. General PTX support remains open. Driver handles remain unsupported.
- [CUDA files](benchmarks/field/BINARY.md) · The same interface accepts a single embedded PTX profile in selected CUDA 12.6 fatbins. The [SM89 translator](benchmarks/field/SM89_FINAL.md) ran all 400 fixed kernels from both standalone cubins and machine-code-only fatbins on M5, including all 78 images with internal functions. It still requires a supported single-entry image. See [numerical limits](benchmarks/field/SM89_FINAL.md#timestep-precision) before relying on large timestep embeddings.
- CuPy `RawModule.compile()` can prepare source kernels on MPS, including explicit template specializations. This requires compiler mode and no compiler log stream. Driver modules and external device pointers remain outside this path.

## Source and decoder updates in v0.31

- CUDA device code can use FP32 `ceilf`, `roundf`, `truncf`, `log2f` and `exp2f`. The Clang compiler accepts simple conditional directives around numeric flags, including in CuPy modules and inline extensions. Both branches still undergo source checks. Arbitrary preprocessing and host build tools remain outside this path.
- Masked Triton vector programs can use additional `tl.math` unary calls. [Tests](tests/test_portable_math.py) include offset outputs and a partial final block.
- [Reserved Transformers caches](GUIDE.md#reuse-the-cache-during-generation) accept chunks of one to eight tokens with matching geometry and enough capacity. The optimized FP32 decoder recognizes equivalent rotary and RMS normalization operations on the tested M5. See [measurements and restrictions](validation/round132/README.md).

## Compact projections in v0.30

[Optional packing](GUIDE.md#pack-weights-for-repeated-generation) supports 1, 2, 4 or 8 input vectors and ordinary parameter bias on the base Apple M5 with PyTorch 2.9.1. It still requires FP32 inference with versioned, BF16-exact weights. The 12-bit copy can refer back to the FP32 source or give way to checked BF16 storage. [See the tested models and limits](validation/round131/README.md).

## Weight checks in v0.29

[Batching first-use checks](validation/round130/README.md) reduces CPU waits for the optional packed route. Every candidate must still pass both exactness checks before reuse. For the older BF16 Qwen benchmark, see the [native MPS prefill check and explicit mask workaround](benchmarks/community/README.md#earlier-1024-token-benchmark).

## Weight packing in v0.28

[Optional weight packing](GUIDE.md#pack-weights-for-repeated-generation) speeds up repeated single-token inference for eligible bias-free FP32 projections on the tested base M5 with PyTorch 2.9.1. It checks exact BF16 representability and the first projection result before reusing a copy. See [measurements and memory costs](PERFORMANCE.md#packed-linear-weights-for-decoding).

## Cache reuse in v0.27

[Opt-in cache reservation](GUIDE.md#reuse-the-cache-during-generation) supports single-token updates to ordinary Transformers 4.57.x dynamic caches in MPS inference. Treat returned views as read-only. See the [three-model validation](validation/round128/README.md) for exact comparisons and scope.

## Tiled attention in v0.26

On the tested Apple M5, inference with head width 32 or 64 and at least 128 queries and keys can use [8-query by 16-key Metal tiles](metalport/tiled.metal). They maintain a running FP32 maximum, weight sum and numerator. They avoid a full score matrix. Input packing and the output still require storage. Supported inputs include suffix-aligned causal or sliding windows, explicit boolean masks shaped `[batch, 1, queries, keys]`, and FP16 or BF16 sparse blocks in multiples of 16. PyTorch causal SDPA uses this path only for square inputs. FlashAttention supports unequal lengths. The unmasked route also requires at least 524,288 scores and explicit opt-in.

The [single-token rotary path](metalport/tiled.py) serves a separate set of FP16 or FP32 grouped-query shapes with a contiguous single-sequence cache, FP32 rotary tables covering the entire head, and a final length of 1,024 to 32,768. The read kernel appends the fresh key and value during attention. A separate reduction combines the partials. Paged, reordered and multi-token appends retain their earlier paths. See [the benchmark and controls](validation/round127/README.md).

## Attention in v0.25

The [FP32 fast path](metalport/sdpa_layout.py) handles unmasked inference with equal head counts, widths 32, 64, 80, 96 or 128, at least 256 keys and queries, and 2²⁰ through 2²⁵ total scores. Other shapes retain their existing routes. [Benchmark details](PERFORMANCE.md#dense-attention-and-long-context-generation) include short inputs where native MPS remains faster.

The FlashAttention adapter can read grouped FP16 and FP32 caches directly for one to eight queries and 1,024 to 32,768 keys. The [Transformers compiler path](validation/round125/README.md) supports standard causal batches with boolean left or right padding. Arbitrary fused kernels, packed documents and automatic gradients remain outside this path.

## Experimental compiler

Install from this checkout and explicitly enable compilation for a trusted inference project.

```sh
python3 -m pip install '.[compiler,cuda-source]'
PYTORCH_ENABLE_MPS_FALLBACK=0 metalport run --compiler --root . scripts/infer.py
```

The default runner keeps its existing adapters. In compiler mode, CUDA C++ and unknown CuPy device sources can use Clang's CUDA frontend without installing the CUDA toolkit. Clang also supplies typed syntax trees for supported PyTorch host bindings. The [LLVM backend](metalport/compiler/ir.py) verifies device IR with llvmlite, resolves pointer origins and emits Metal for basic blocks, branches, loops and simultaneous PHI transfers. [Shared storage](metalport/compiler/shared.py) tracks initialization and barrier phases. [Launch checks](metalport/compiler/launch.py) stage output writes until the device reports success. The extra buffers and host synchronization cost time.

| Entry | Supported in this compiler path | Examples outside it |
| --- | --- | --- |
| CUDA C++17 | Scalar control flow, templates, linked device helpers, 3D grids, barriers, checked static and dynamic shared arrays, checked partial-mask shuffles, votes, int64 storage, bitwise atomics, global FP16 adds, global and shared FP32/int32 adds and int32 min/max/CAS | General device libraries, independent thread scheduling, arbitrary PTX, memory orders and tensor cores in CUDA source |
| Triton 3.5.1 | LLVM specializations, masked memory, vector operations, checked shared scratch, multi-warp reductions, masked FP16 and BF16 matrix loops with FP32 accumulators and literal tuning configurations | Arbitrary inline assembly, asynchronous copies, other matrix formats and general tuning callbacks |
| PyTorch extensions | Typed wrappers, FP32/FP16 dispatch, sibling headers, vector outputs, tensor checks, output buffers, nested calls, branches, chained launches, dynamic shared size and linked device definitions | Arbitrary host C++, custom build systems, external headers and streams in host wrappers |
| CuPy | Resident arrays, dense Metal DLPack exchange, explicit copies, offset views, optional buffers, source modules, qualified template names, decimal defines, borrowed MetalPort queues and events | General binary modules, driver pointers, external streams and general NVRTC options |
| Attention | FX score and mask functions, checked direct and computed capture indices, forward BlockMask, GQA, unequal widths, LSE, maximum scores and selected KV-cache appends | Arbitrary Python, unrestricted gathers, general cache mutation and backward |

For global FP16 atomic addition the compiler stages the buffer and updates one half of a 32-bit word using compare-and-swap. It pads the last word of odd-length buffers while enforcing the original length. Collision order can change floating-point rounding. A direct read may select shared memory or a read-only global input at a control-flow join. Writes through that mixed pointer remain unsupported.

The [five compiler suites](benchmarks/compatibility/README.md) exercise 400 fixed cases. Compiler mode now resolves unambiguous CUDA C++ entry names through Clang, tracks same-thread updates in global and shared memory, and accepts two-dimensional shared arrays. Conflicting accesses from different threads, out-of-bounds accesses and mismatched barrier arrivals reject a launch before the caller's output buffers are updated. Some legitimate sharing patterns remain outside this conservative ownership rule.

The compiler uses [paired FP32 arithmetic](metalport/compiler/wide.py) for a bounded subset of FP32 expressions widened by C++ literals. Its precision and exponent range are limited. Double buffers and general IEEE FP64 arithmetic remain unsupported. Math functions and Triton exponential instructions use numerical tolerances. The compiler recognizes specific cache-policy hints on Triton loads without attempting to reproduce NVIDIA cache behavior.

Inline wrappers now support bounded shape lists, selected tensor options, contiguous inputs, checked views and partially written initialized outputs. Recognized optimization flags and the CUDA runtime link flag are accepted as build metadata. No host library is linked. In compiler mode CuPy tries the checked LLVM path first, including for kernels recognized by existing pointwise adapters.

The table includes [round 123](validation/round123/README.md) and the [v0.21 compiler benchmark](benchmarks/compatibility/README.md). See [round 122](validation/round122/README.md) for v0.20 coverage.

The warp compiler checks that the mask matches the lanes actually executing the instruction, and that each shuffle source participates. Divergent lanes cannot wait for later arrivals at that instruction. Static Triton methods can be selected with `compile_triton(path, "ClassName.kernel", command=argv)`. The worker receives the static JIT function, top-level JIT helpers and referenced numeric or boolean literal `tl.constexpr` globals. The surrounding class and scheduler stay outside this route.

For file-based extensions the compiler expands quoted sibling .h, .hpp and .cuh files and honors `#pragma once`. It rejects linked headers, parent paths and include cycles without guards. Numeric definitions such as `-DTHREADS=128` and `-DGAIN=0.125f` are accepted. The typed dispatch subset covers FP32 and FP16 branches using reference-capturing, immediately invoked void lambdas. No native build scripts run.

Multiple exports for one source digest and entry name may share a bundle. Include enough explicit launch settings to select exactly one variant by dtype, constexpr values, warp count, stage count and FP fusion. The compiler rejects ambiguous matches. [Scratch storage](metalport/compiler/tile.py) supports up to 12 KiB. The current matrix lowering covers FP16 or BF16 inputs and FP32 accumulation of the tested m16n8k16 instruction.

Two optional measurements affect selection. A supported literal `@triton.autotune` list uses a local worker and up to 16 configurations with disjoint contiguous inputs and complete output writes. It compares trial outputs and reuses the fastest valid configuration for matching scalar arguments, tensor layouts and resolved grids. Separately, `--tune-metal` can test native SIMD-group matrix instructions against shuffles on this device. It requires matching outputs and at least 1.05× in each of two timing windows. Selection is local to the session. Trial equality applies only to measured inputs.

The CuPy route accepts `Stream(null=True)` on the default queue. For `Stream(non_blocking=True)`, use `--compiler --native-streams` on the [tested PyTorch build](#native-queues-and-allocator). Events belong to the current session. Checked submissions synchronize for errors, so passing event-order tests establishes no concurrency speedup.

In compiler mode, `cupy.from_dlpack` can share storage with a local array or MPS tensor. A trusted producer on Metal device zero can also export nonempty, contiguous base storage via the DLPack protocol. That producer must synchronize its writes before handing off the buffer. Use `copy=True` for independent storage. Export to `torch.from_dlpack` requires offset zero and contiguous, nonempty storage. The exporter synchronizes the active queue. Raw input capsules are unsupported.

[CuPy interoperability checks](validation/round174/README.md) cover positional and keyword launches, dynamic shared memory, optional pointers and modules that import a kernel factory from another local file. The compiler specializes a nullable pointer per launch and rejects null if an access survives. Such kernels require launch arguments before compilation.

A direct `cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)` can borrow the active MetalPort queue. The same applies to the default queue. The local `.ptr` values for queues and array storage retain their owners and cannot be converted to driver addresses. Integer handles and foreign queues are unsupported. Use a recorded event to query completion on the default queue. Multiple queues require the [native build](#native-queues-and-allocator).

Compiled attention can index FP32, FP16, BF16, int32 and boolean MPS tensors. Computed integer indices use checked GPU reads and support negative indexing. An invalid lookup rejects the result. Up to six extra buffers include the optional forward block map and index error flag. Block metadata validation uses the CPU. The LSE-returning cache path reads contiguous physical pages and pending appends directly. Query and key rotation share a separate dispatch. Cache writes occur after computing results for every batch row. [Measurements and limits](PERFORMANCE.md#compiler-transfer-and-direct-cache-reads) cover the new paths.

For supported Triton kernels you can use PyTorch MPS tensor operations directly. Try the [masked tail example](benchmarks/field/compiler_pair/example.py) from the repository root.

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 python -m metalport run --compiler --triton-blocks benchmarks/field/compiler_pair/example.py
```

Use `use_compiler(triton_blocks=True)` with `metalport.enable("mps", root=...)` in Python. In inference mode the host evaluates bounded control flow and MPS executes tensor operations. The path supports selected range masks, block pointers, scans, pure single-expression device helpers, literal tuning lists and isolated contiguous in-place updates. It can issue several GPU operations per program. See [paired results and limitations](benchmarks/field/compiler_pair/README.md).

The [Triton exporter](metalport/compiler/triton_export.py) requires a local upstream toolchain. Supply a trusted executable with `--triton-worker` for specialization at launch, or a trusted JSON list from that exporter with `--triton-exports` for ahead-of-time use. The [offline example](validation/round121/README.md) uses Linux amd64 Docker on Apple silicon. Neither the worker nor the NVIDIA compiler is required to execute matching precompiled exports. The worker receives source and specialization values. A digest associates each ahead-of-time export with its Python file. This is a freshness check only. Use trusted inputs throughout, including scripts, compilers, IR, exports and FX callables. Compilation is not a sandbox.

For direct use, `metalport.compiler.cuda(source, name)` returns a kernel with `launch(grid, block, args, full=True)` for complete output coverage. The default `full=False` preserves untouched values. Use this default and initialized storage for atomic targets. FP32 atomic addition order can vary. Keep ordinary accesses separate from global atomic targets for the entire launch. Separate ordinary and atomic accesses to shared locations with a block barrier. A single external shared array accepts `shared_mem` in bytes, with up to 3,583 tracked 32-bit elements across all shared arrays. Use contiguous MPS tensors in inference mode. Writable allocation ranges must be disjoint. The runtime rejects unsupported operations, conflicting stores and detected bounds failures. The default per-thread budget is 16,384 basic blocks. Kernels with private arrays can use 65,536 blocks and up to 512 private FP32 or int32 elements per thread. Synchronized kernels can use 131,072 blocks and 16,384 phases. Static shared arrays above 3,583 words can use per-block GPU scratch up to 16,384 words per block and 64 MiB including access tracking per launch. Undefined CUDA behavior and numerical agreement with NVIDIA hardware are outside the guarantee.

```python
from metalport.compiler import compile_attention, use_compiler
import metalport

with use_compiler(), metalport.enable("mps", root=project_root):
    attend = compile_attention(
        lambda score, b, h, q, k: score - 0.01 * abs(q - k),
        lambda b, h, q, k: k <= q,
    )
    result = attend(query, key, value)
```

The [FX frontend](metalport/compiler/attention.py) specializes pure scalar functions. Q and K indices are zero-based within the supplied tensors. Encode any cache offset explicitly. An optional dense mask is applied before the modifier. Use finite Q, K and V values. The compiled dense path accepts up to 4,096 queries, 32,768 keys and widths through 256, subject to storage and indexing bounds. [Measured inputs](PERFORMANCE.md#compiler-validation-on-m5) cover a subset of those limits.

## Masked Triton kernels

MetalPort can translate a small class of original Triton functions without a model-specific adapter. Run `metalport prepare path/to/project` to see which functions qualify. A successful static match still needs a valid launch. Pointwise calls appear as `triton.pointwise/torch` and block reductions as `triton.reduce/torch`. The [source planner](metalport/vector_plan.py) reads Python syntax without importing Triton or executing the target. The [runtime](metalport/vector.py) applies vectorized PyTorch operations on the selected device. It does not generate a fused GPU kernel.

* Use top-level `import triton`, `import triton.language as tl` and plain `@triton.jit`. All decorated kernels in the module must fit. The supported host helper is `triton.cdiv`. A mixed module with unsupported kernels or additional Triton APIs stays on its original import path.
* Use a linear lane index from `program_id(0) * BLOCK + arange(0, BLOCK)`. Each lane load and store uses that offset and the keyword mask `offsets < n`. Both addition orders work. Arithmetic includes comparisons with `tl.where`, minimum, maximum, sigmoid, exponential, logarithm, square root, reciprocal square root, absolute value, erf and explicit casts. A constexpr condition can specialize to false. An FP16 pointer-type test with two validated branches can select a dtype-specific expression.
* Launch exactly `ceil(n / BLOCK)` programs on a 1D grid with a power-of-two block up to 2²⁰. Use a positive int32 length and contiguous buffers with the same device and FP16, BF16 or FP32 dtype. Each lane buffer must have n elements. Multiple trailing stores use distinct destinations. A pointwise input can be updated through its own parameter. A separate parameter cannot share storage with a destination. Multi-output execution stages all results before writing and records `/multi_output`. Rounding can differ from CUDA.
* FP32 operations include `tl.sum`, `tl.min`, `tl.max` and inclusive `tl.cumsum` with an explicit scan axis. Lower precision data must be promoted before reduction. Use zero or signed infinity for masked loads. One program can reshape lanes into a static 1D or 2D power-of-two tile and reduce in stages. Flatten lane results before a masked store. A scalar store at `output + program_id` needs one element per program. No cross-program scan or reduction, overlapping writes or in-place tile reduction.
* Atomics, arbitrary vector strides, general branches, autotuning and inline assembly still need other implementations. See the [operator checks](PERFORMANCE.md#attention-and-multi-output-kernels). An isolated mathematical backward formula can run as an inference operation. This does not enable training.

## Reviewed tile programs

The [planner](metalport/vector_plan.py) also compares the syntax of two reviewed Triton kernels after normalizing function and local binding names. The original softmax route accepts FP16 or FP32 rows with unit column stride and a block covering the row. The grouped matrix multiplication route accepts FP16 operands and output, matching positive matrix strides, an exact 1D launch grid and an empty activation. It accumulates in FP32. These routes implement the numerical operation in PyTorch. Different address formulas or loop bodies need review. The [measurements](PERFORMANCE.md#cuda-extensions-and-block-fp8) isolate the JIT definitions from CUDA driver setup and autotuning.

The local [matrix planner](metalport/matrix_plan.py) additionally checks explicit row, column and optional batch axes with zero-filled, masked K loops. It supports FP16 or BF16 inputs and output, FP32 accumulation, explicit matching strides, transposed views and optional ReLU, sigmoid or SiLU before the output cast. Input batches may share a weight. The output must have independent storage and provably non-overlapping stores. Launch an exact two- or three-dimensional grid with power-of-two tile edges of at least 16. The adapter uses PyTorch matrix multiplication and a separate activation. See the [tested syntax](validation/round23/fixtures.py) and [measurements](PERFORMANCE.md#masked-matrix-products). Unrecognized indexing, scheduling or epilogue code still requires review.

The [row planner](metalport/softmax_plan.py) also supports direct and three-pass stable softmax with checked row strides, single-program row ownership, explicit FP32 arithmetic, and a full-width store with optional prefix or causal masking. Padded rows have unit column stride. Int32 prefix lengths at or below zero yield zeros. Larger lengths clamp to the width. The single-pass block must cover the row. The loop may span many blocks. No arbitrary attention bias, dropout or shared cross-program reductions. [Very wide FP16 rows](PERFORMANCE.md#stable-row-softmax) may lose normalization accuracy.

## Block FP8 and extension loaders

[Block-scaled FP8](metalport/fp8.py) provides `act_quant`, `weight_dequant` and `fp8_gemm` for the reviewed inference kernel module. Metal kernels encode and decode E4M3FN byte storage. Activation scales cover contiguous blocks in each row. Weight scales cover square tiles. The GEMM uses 128-wide blocks with FP32 products and tile scales. The output follows the default floating dtype. Quantization can change model behavior. Existing floating-point weights are never automatically quantized. There is no general FP8 arithmetic backend, distributed execution or automatic model sharding.

For `torch.utils.cpp_extension.load` and `load_inline`, [the adapter](metalport/extension_ops.py) checks both source-file digests and the requested build options before replacing a CUDA extension. It recognizes forward linear or leaky ReLU with optional bias, and 2D upsampling, FIR filtering and decimation with padding or cropping. Other CUDA builds are rejected at this boundary. Ordinary non-CUDA builds retain their original loader. The legacy torchvision `range` keyword maps to `value_range` on verified save-image and grid functions. The [replay guide](validation/round21/README.md) identifies the tested revisions.

The [correlation sampler](metalport/corr_sample.py) implements one-dimensional, zero-extended linear interpolation on contiguous B × H × W × D volumes. The [package check](metalport/extensions.py) recognizes a missing `corr_sampler` import only with one matching setup script, C++ binding and CUDA source under the project root or an immediate subdirectory. It leaves a resolvable module and modified source alone. It does not run setup code. Static scans still flag native build files and calls whose arguments cannot be checked until execution.

Use FP32 or FP16 volumes, contiguous FP32 B × 1 × H × W or B × 2 × H × W coordinates and radius 0–128. Only the horizontal coordinate contributes. The FP32 MPS route uses [Metal](metalport/corr_sample.metal) within its supported indexing range. The reference uses PyTorch gathers. No backward pass. The inline loader accepts one exact source per language, existing bindings and default build options with optional verbosity. See the [unchanged demo and independent loader probes](validation/round25/README.md).

## Checked CuPy arrays

The local [planner](metalport/cupy_plan.py) routes selected top-level `import cupy as cp` programs through [PyTorch-backed arrays](metalport/cupy_ops.py) with NumPy for explicit host transfers. Optional imports and unknown raw source remain under review. Use FP16, FP32, int32 or int64 for array creation. Implicit FP64 is rejected. Positive slices, reshape and transpose support views. Host transfers copy, including the CPU control. A same-device `asarray` with compatible order and dtype can share storage. Explicit no-copy requests fail when a conversion is needed. Use arrays only inside a matching inference session.

A checked RawKernel accepts two contiguous FP32 inputs and a separate contiguous output of equal size. A literal kernel can apply addition, subtraction or multiplication at a linear thread index. Launch exactly one thread per element or use the checked int32 upper-bound guard and covering 1D grid. The planner and runtime both validate the source. There is no CUDA compilation, raw pointer interop, stream support, shared memory, implicit host conversion or general CuPy API. [Validation](validation/round26/README.md) covers the exact cases measured.

## FlashAttention inference

The [pretrained transfer tests](benchmarks/field/TRANSFER.md) cover separate packed rotary QKV dispatch, full four-dimensional attention masks, and signed 64-bit mask captures checked before conversion to 32-bit indices. The packed registry integration targets 4.57.x. For supported Transformers 4.57.x and 5.25.x models, set `METALPORT_HF_SDPA=1` with the compiler and a project root to keep the model’s own mask builder while routing FlashAttention 2 requests through [scoped SDPA interception](benchmarks/field/ORDERED.md#eight-new-checkpoints).

The [local adapter](metalport/attention.py) supports dense Q/K/V, packed KV and packed QKV plus the corresponding three variable-length functions. Use BTHD or packed token-major data with matching FP32, FP16 or BF16 type and head width. The query head count must be a multiple of the KV head count. Causal masks align at the bottom right. Local windows, softcap and FP32 ALiBi slopes use tiled FP32 scores. Uniform sequences use one batch. Ragged segments run separately, including empty segments, without a globally padded tensor. Reading int32 offsets on the host synchronizes execution.

`flash_attn_with_kvcache` reads or appends to a contiguous or paged cache with per-query lengths and optional cache batch indices. Supply a valid prefix length to append. For left-padded requests, pass one int32 `cache_leftpad` per request on the query device. Prefix lengths include padding. Reads skip it and appends and rotary positions still use the original physical length. See the upstream [cache indexing](https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/src/block_info.h) and [rotary offsets](https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/src/flash_fwd_kernel.h). Compiler mode supports `return_softmax_lse=True` for reviewed MPS layouts. Repeated writes to one row, manual split counts, dropout and attention probability outputs remain unsupported. The [transfer probes](PERFORMANCE.md#attention-and-multi-output-kernels) cover only the listed inference calls.

## Dense xFormers attention

Required imports of `memory_efficient_attention` and `unbind` from `xformers.ops` can use [PyTorch SDPA](metalport/xops.py) for BMK, BMHK and BMGHK. Expand grouped KV heads explicitly. Use matching batch, heads, dtype and device. Value width may differ. Supported biases include exact-shape additive tensors, upper-left and bottom-right causal masks, block-diagonal sequences, local windows and selected padded keys through `fmha.attn_bias`. The adapter can pack and split compatible tensor lists. Dropout, forced operators, output type conversion and unknown biases are unsupported.

Imports guarded by a conventional `try` with an `ImportError` handler retain upstream behavior. Set `METALPORT_OPTIONAL_XFORMERS=1` for both preparation and execution to try routing supported optional imports. [Depth Anything V2](PERFORMANCE.md#spynet-and-attention-transfer) ran faster with its built-in implementation. Leave the variable unset unless you have measured the effect.

## Local vision adapters

MetalPort extends the ungated FP32 selective scan to B and C shaped [batch, state, length]. Each state sequence is shared across channels. The same grouped Metal implementation handles both shapes. The [MambaVision tests](PERFORMANCE.md#vision-and-frame-interpolation) use timm 1.0.32 with zero data loader workers. Spawned child processes do not inherit the local import hooks.

Two additional reviewed CuPy modules route to radius-four correlation and forward splatting. The splat accepts FP32 NCHW values, pixel displacements shaped [batch, 2, height, width] and optional one-channel weights. Supported modes are sum, average, linear and exponential weighting. Source pixels outside the destination contribute only through in-bounds neighbors. Nonfinite destinations contribute nothing. The Metal implementation uses floating-point atomics, so bitwise repeatability is not guaranteed.

For code that uses `torch.ops.aten.grid_sampler_2d_backward(...)[0]` as an inference operator, the in-memory transformation handles only the input projection with an input-only mask, zero padding, bilinear sampling, equal spatial sizes, FP32 MPS tensors and `align_corners=False`. Other calls retain PyTorch behavior. This does not add general backward or training support. See the [replay guide](validation/round19/README.md).

## New in v0.15

The [CUDA and Triton adapters](PERFORMANCE.md#custom-cuda-and-triton-kernels) add inference support for three operator families. The [replay guide](experiments/next/round18/README.md) shows how to set the project root and run the original scripts. Keep model sources beneath the root. Installed packages outside it remain outside the transformation scope.

| Upstream contract | Local implementation and limits |
| --- | --- |
| Compiled filtered Snake activation | A reviewed build recipe and matching CUDA, C++ and header digests select a Metal shader. FP32 batch × channels × time, 2× sampling, replication padding, 12-tap filters and per-channel log parameters only |
| Gated selective scan and Triton state update | Metal recurrence with FP32 accumulation, FP16 or FP32 inputs, up to 32 state elements, shared input-dependent B/C, softplus, bias, skip and gate. The single-step route updates the caller's state in place |
| Triton residual RMSNorm and LayerNorm | PyTorch operations on the selected device with FP32 normalization and optional residual output. Inference only |

With `--compiler` and `METALPORT_MPS_GRAPH=1`, [`torch.cuda.make_graphed_callables`](benchmarks/field/MIXED_REPLAY.md#guarded-callable-capture) uses guarded export for fixed-shape inference with tensor inputs. It requires disabled gradients and eval modules. Callable pools and training are unsupported.

With `--compiler` and `METALPORT_MPS_GRAPH=1`, calls to `torch.cuda.CUDAGraph()` and `torch.cuda.graph(g)` can use a synchronous MPSGraph executable. Use fixed, disjoint MPS allocations on one thread with gradients disabled. The [example and limits](benchmarks/field/REPLAY.md) list supported operations and PyTorch builds. The [new replay tests](benchmarks/field/TRANSFER.md) cover complete decoder steps, guarded mask branches, RNG state, pool reuse and stream ordering.

For fixed eval modules with tensor predicates, [capture_control and capture_choice](benchmarks/field/GRAPH_LIFETIME.md) lower supported branches to native MPSGraph control flow. The same report covers staged mutable input pools, explicit three-queue commands, unsupported operations and the pending CUDA comparison. These APIs are opt-in.

For models that need changing input sizes, [`capture_dynamic`](benchmarks/field/DYNAMIC.md#try-it) exports a symbolic inference program. Declare bounded dimensions with `torch.export.Dim` and call `graph.replay(*inputs)` with new MPS tensors. This API returns fresh results. Model parameters and buffers stay read-only. For disjoint cache tensors, [declare mutable inputs](benchmarks/field/DECODE.md#dynamic-caches) by argument position. Staged replay copies the cache before execution. Exclusive owners of compatible indexed caches may opt into `state_mode="journal"`. This updates storage in place and restores saved rows or supported non-overlapping views in reverse order on a replay error. A graph seeded with `graph.manual_seed(seed)` advances its own MPS random sequence only on success. It temporarily uses the default MPS generator, so exclude unrelated MPS draws during seeding and replay. Set `fuse_attention="scores"` to fuse pointwise operations while preserving native softmax and matrix multiplication. Use `fuse_attention="auto"` for the same score pass when some graphs may contain only native SDPA. Inspect `graph.fusions` and `graph.native_sdpa_sites` to check what ran. Set `fuse_attention=True` to lower supported FP32 score expressions, SDPA calls and dense FlashAttention adapters to Metal. Export requires a trusted eval module, inference mode and a supported PyTorch build.

With graph capture enabled, set `METALPORT_GRAPH_BACKEND=aten` for [ordered replay](benchmarks/field/ORDERED.md#use-it). It preserves PyTorch operator boundaries, accepts checked gather operations, and uses the native MPS allocator. Replay can allocate temporary storage. For FP16 models sensitive to attention overflow, the separate `metalport.sdpa_layout.fp32_sdpa()` context widens attention during prefill and capture. It changes the arithmetic.

By default, MetalPort selects upstream eager decoding for the reviewed graph-enabled decoder and reports `cuda_graph/eager`. The adapter rejects CUDA event timing. Unknown graph dispatchers and arbitrary CUDA or Triton source still need review. A simple if/else that only selects a Torch device, optionally seeding CUDA, now follows the requested accelerator. Standalone capability checks keep their native behavior.

MetalPort supports legacy `tensor.type(name)` calls with common CUDA tensor type strings and the corresponding strings returned by MPS tensors. This lets code construct a grid on CPU and convert it with `grid.type(features.type())` on MPS. Explicit unsupported types still use PyTorch's error handling.

For projects that pass NumPy float64 arrays directly to `torch.as_tensor` or `torch.tensor` with an MPS or redirected CUDA device, the runner offers `--exact-fp32-inputs` before the script path. The Python equivalent is `exact_fp32_inputs=True`. The option permits FP32 only when the dtype is inferred and every value is finite and survives the FP32 round trip. Explicit dtypes and CPU inputs keep their usual behavior. The check protects the input values. Later calculations can still differ in FP32, so compare outputs with a reference. This option is off by default and was tested on [SAM point prompts](PERFORMANCE.md#three-more-vision-projects).

See [placement and Metal tuning](SPEED.md) for the optional lower-overhead source mode and per-shape kernel trials. Both are opt-in.

## Try the included example

Use Python 3.11 or newer and an arm64 PyTorch build with MPS support on the Mac. From the extracted source directory, install the local package in a virtual environment. The core dependency is PyTorch 2.9 or newer. The tested version is 2.9.1.

```sh
python -m pip install .
metalport prepare examples/compat --strict
metalport run --device cpu examples/compat/inference.py --tokens 19
metalport run --report routes.json examples/compat/inference.py --tokens 19
```

The example starts with a CUDA-oriented module and an import from FlashAttention. It checks the result against an explicit CPU attention calculation. The final command targets MPS. Use a fresh report path for each invocation. The report records relative source paths, applicable rules and observed call counts. A source rule can occur in an unexecuted branch. Counts for adapters record completed calls.

## Run a model

Install the model's ordinary dependencies and obtain its weights according to its instructions. In the model repository, start with the inspection commands.

```sh
metalport audit .
metalport prepare . --json
metalport run --root . --report inference-routes.json scripts/infer.py --seed 108
```

- **audit** and **diff** remain source inspection tools. The proposed MPS edits from diff are independent of the automatic runner.
- **prepare** compiles a plan in memory without importing Torch or running the target. It examines Python files, native CUDA files, requirements text files and pyproject.toml. It checks for missing top-level packages, including potentially optional imports. It does not install dependencies. With `--strict`, review items or an empty scan produce a nonzero exit status. A clean plan cannot establish runtime compatibility.
- **run** executes trusted code with the caller's permissions, just like Python. It builds routes on demand and requires no saved plan. Put runner options before the script. Arguments after it belong to the target. The root defaults to the script directory. Set `--root .` for sibling packages. The runner leaves source and bytecode for transformed files unchanged. The script can still read, write, download and execute code. Review unfamiliar projects first.
- The default target is MPS. If MPS is unavailable the session fails. Explicit `--device cpu` is useful for compatibility checks. MetalPort rejects `PYTORCH_ENABLE_MPS_FALLBACK=1` on MPS. Application code can still choose CPU operations. Use `model.eval()` in your inference code.

## Python API

```python
import torch
import metalport

with metalport.enable() as run:
    model = torch.nn.Linear(4, 2).eval().cuda()
    x = torch.ones(1, 4, device="cuda")
    print(model(x), run.counts)
```

For a longer scope, call `metalport.enable()` followed by `metalport.disable()` in a finally block. Activation takes effect immediately. Prefer the context manager to restore the previous inference and device modes on errors. The placement mode uses PyTorch's TorchFunctionMode. It leaves Torch's global CUDA functions and capability probes intact.

To route dependency imports and recognized runtime calls in local source modules, pass `root="."` and import your model **inside** the context. The directory must already be on the Python import path. The root hook applies to newly imported Python source under that directory. It cannot rewrite an already compiled caller, installed libraries outside the project, or previously imported modules. Imported modules remain in Python's module cache. Use a fresh CLI process for independent projects. Use one scope per thread and avoid concurrent module imports, nested scopes or multiprocessing.

## Supported boundary

| Request | Behavior |
|---|---|
| Tensor or module `.cuda()`, `.to("cuda:0")`, common Torch factories with `device=`, `torch.device("cuda")` | Redirect device zero. Reject other CUDA indices. Leave explicit CPU, other devices and dtype-only casts alone. |
| Literal `"cuda" if torch.cuda.is_available() else "cpu"` | Select the target inside transformed source. Standalone CUDA capability checks keep their native behavior. |
| Direct Torch checkpoint loads in transformed source | Map CUDA and CUDA device zero tags to the selected device by default. Preserve CPU tags, custom map functions and PyTorch's weights-only policy. |
| Direct `torch.cuda.synchronize()` and `empty_cache()` | Call MPS equivalents or finish immediately on CPU. |
| Torch Hub URL loaders and model zoo aliases | Apply the same checkpoint mapping while preserving loader options. |
| CUDA seeds and autocast contexts | Seed the selected device and route FP16 or BF16 autocast scopes. Availability probes retain PyTorch behavior. |
| Local `torch.nn.functional.grid_sample` calls | For 2D bilinear border sampling with `align_corners=True`, clamp normalized coordinates to the outer pixel centers on MPS. Other modes use PyTorch directly. |
| Recognized local CuPy modules | Replace reviewed kernels with FP32 correlation, adaptive separable convolution or bilinear forward splatting. See the [registry](metalport/extensions.py). |
| FlashAttention function and packed QKV imports | [Dense, packed and ragged inference](#flashattention-inference), including grouped heads, windowing and selected cache calls. |
| Single-device DataParallel | Keep the wrapped module and checkpoint key prefixes on one device. Multiple GPUs and interprocess CUDA memory sharing remain unsupported. |
| Mamba selective scan imports | Grouped FP32 scan and the gated FP16/FP32 inference subset described above. |
| MMCV modulated deformable convolution imports | Supported FP32 subset. Install compatible torchvision, for example via `python -m pip install '.[vision]'`. Other MMCV imports may still require MMCV. |

Source rules support explicit imports of known symbols. The authoritative list is in [audit.py](metalport/audit.py). Alias handling is heuristic. Dynamic imports, arbitrary CUDA extensions, custom Triton programs, streams, CUDA graphs, fused quantization formats, distributed execution and training may require new adapters. Other precision policies, generators and compiled graphs need individual review. The package provides no binary emulation. Choose representative inputs and compare model outputs with a known reference before relying on a new port.

## Local checks

```sh
python -m unittest discover -s tests -p 'test_compat.py'
python -m unittest discover -s tests -p 'test_framework.py'
python -m unittest discover -s tests -p 'test_motion.py'
python -m unittest discover -s tests -p 'test_speed.py'
```

The [example report](evidence/compat-smoke.json) shows an unchanged two-file script using SDPA. The [nGPT check](evidence/compat-ngpt.json) uses the unedited NVIDIA model definition with a small random configuration, FP32 outer layers and BF16 attention inputs. The final logits had 0.0172% relative L2 error versus an explicit CPU attention reference and the same top token. This checks wiring and one numerical example. The [six pretrained projects](REAL_MODELS.md) also passed on MPS with dynamic placement and with tuned source placement.

To repeat that optional check, place the [pinned nGPT model file](https://github.com/NVIDIA/ngpt/blob/ed19eb232380d41a9d71024b58d2403937d8f2c9/model.py) at `.cache/sources/ngpt.py`, install NumPy, then run `python validate_compat.py`. The check verifies its SHA-256 before import. The source bundle omits third-party models, weights, caches and generated media.

## Local precision and state updates

The [FP8 helpers](metalport/fp8.py) support E4M3FN and E5M2 storage. Use `encode(x, dtype, saturate=True)` for clamped conversion. Default conversion follows the PyTorch cast. For a CPU checkpoint mapping, `load_scaled_weights(state, {"q.weight": ("q.scale", "row", 128)}, device="mps")` decodes selected matrices to FP32 by default. Scale tensors are positive FP32 scalars, rows sized M×1, columns sized 1×N or a ceiling-divided square-block grid. The last parameter specifies the block size. No automatic quantization occurs.

Redirected enabled autocast checks that the requested dtype took effect. The mixed normalization and explicit BF16 FlashAttention and xFormers adapters widen their calculation to FP32. The session reports these conversions. See [numerical differences](PERFORMANCE.md#precision-on-two-transformers).

The [grouped scan](metalport/state_scan.py) supports up to 256 states and FP32 recurrence, including widening FP16 or BF16 inputs. [Mamba-2](metalport/ssd.py) accepts dense BTHP activations and matching grouped BTGS coefficients. Int32 sequence changes reset recurrence and the split convolution. Single-device eager inference supports token updates and final state retrieval. Packed variable-length returns and general graph capture remain unsupported.

## Local MMCV detection operators

Use direct imports from `mmcv.ops` for `DeformConv2d`, `DeformConv2dPack`, their modulated variants, `deform_conv2d`, `modulated_deform_conv2d`, `RoIAlign`, `roi_align`, `nms` and `batched_nms`. Use FP32 tensors and matching torchvision. Average ROI alignment supports aligned and legacy coordinates and fixed or adaptive sampling. Batch indices and region bounds are validated on the host via synchronized scalar checks. NMS handles axis-aligned boxes with integer labels. Ties may differ between backends. Rotated boxes, soft NMS, max ROI pooling and general MMCV extensions are outside this subset. See [detector measurements](PERFORMANCE.md#faster-r-cnn-detection).

## Eager inference and explicit gradients

The [single replay matcher](metalport/eager.py) can select an explicit eager branch for one CUDA graph recording of an identical callable and arguments, followed by exactly one replay. It preserves ordinary updates and RNG behavior for the [tested wrappers](tests/test_eager_choice.py). Graph caches, additional statements and real capture remain unsupported.

Direct seven-argument positional `torch.ops.aten.grid_sampler_2d_backward` calls now support FP32 MPS input and grid gradients for bilinear and nearest sampling, both alignments and zeros, border or reflection padding. Grid magnitudes must be finite and at most 128. Input accumulation uses unordered atomic adds. Strict deterministic input accumulation is unsupported. The original narrow input projection retains its optimized route. There is no general autograd backend.

For consistent tie ordering across CPU and GPU, set `METALPORT_STABLE_TOPK=1` before importing project code in the runner. Direct `torch.topk` calls on floating tensors use a stable sort with smaller indices first for equal scores. This can change native results and increase workspace. The option excludes tensor methods, scalar inputs and output buffers. See [routing results](PERFORMANCE.md#deepseek-v3-component-results).

## Restricted CUDA source compilation

Install `metalport[cuda-source]` for the [optional CUDA parser](metalport/cuda_subset.py). The [original one-dimensional forms](validation/round31/fixtures.py) use one literal CuPy RawKernel, a single extern C global function, a one-dimensional index, contiguous const FP32 inputs, optional FP32 scalars and a separate output. The compiler emits Metal from a validated expression tree. Arithmetic includes addition, subtraction, negation, multiplication and decimal FP32 literals. The [extended forms](validation/round44/fixtures.py) allow up to eight initialized FP32 locals and conditional expressions comparing two values with `<`, `>`, `<=` or `>=`. Each local is assigned once. A trailing int32 length permits an `i < n` guard or an `i >= n` early return before pointwise work.

A static shared tile must match the block width. Every lane initializes its own slot and reaches the barrier before any exit. A partial tile requires an explicit `i < n ? expression : padding` store with a literal or scalar padding arm. After the barrier, only in-range lanes compute and store results. Reads can address the same, reversed or next lane with wraparound. No macros, arbitrary C++, arbitrary addresses, CUDA compiler flags, streams or device interop. Normal floating-point differences from fusion are possible.

### Rectangular grids

The local [compiler](metalport/cuda_subset.py) also recognizes guarded two-dimensional FP32 RawKernel programs. Derive each coordinate from its matching block index, block dimension and thread index. The two trailing int32 extents are identified by the guard, so either argument order works. Guard the body with both strict upper bounds or return if either coordinate is out of range. One output element belongs to each valid lane. Row-major and transposed indexing can be written directly or stored in local integers inside the guard. A read may also address a width or height vector using a single coordinate.

Pass two-element grid and block tuples in X,Y order. Each grid extent must equal the corresponding dimension divided by its block size, rounded up. The [launch checks](metalport/cuda_launch.py) validate buffer lengths as flat element counts, reject overlapping input and output storage, and require contiguous FP32 storage. The caller chooses the array shape appropriate to the output layout. Mixed access patterns on one input, arbitrary strides, overlapping writes, general two-dimensional shared memory and three-dimensional grids are unsupported. This path applies to [literal RawKernel calls](validation/round45/fixtures.py). The generated C++ wrapper still requires a one-dimensional launch.

### Shared transpose tiles

The [tile examples](validation/round48/fixtures.py) declare a static FP32 array of B rows and B or B+1 columns, with a B × B block of at most 1,024 lanes. Each input lane writes its own shared slot under strict X and Y bounds. After a uniform barrier, the kernel swaps block coordinates, reverses the two bounds and reads the shared slot with exchanged lane indices. The output is row-major in the transposed shape. The compiler checks both guards, the read and write addresses and the square launch. Every active output must have one initialized producer. That producer can then write its value directly to the transposed destination in Metal. General shared-memory communication, looping over multiple rows per lane, and dynamic tiles remain unsupported.

### Block reductions

The [reduction examples](validation/round46/fixtures.py) use a static one-dimensional FP32 tile with a power-of-two width from 2 to 1,024. Each lane stages one value. A guarded tail must supply its own padding value, which participates in the reduction. An unguarded launch must fill every block. An optional local integer can name the X lane.

After the initial barrier, start at half the block width and halve the stride until zero. Only lanes strictly below the stride can combine their slot with the one a stride away using addition, `fminf` or `fmaxf`. Every lane must reach the barrier on every iteration. Only lane zero writes the result to `out[blockIdx.x]`. Supply one contiguous output value per block with separate storage. The generated `empty_like` tensor wrapper cannot represent this compact output.

The [M5 checks](PERFORMANCE.md#cuda-block-reductions) cover finite data and explicit reduction order. NaN handling, signed zero, arbitrary reduction loops, warp shuffles and cross-block synchronization remain unverified.

## Triton constexpr choices

The local [vector planner](metalport/vector_plan.py) can validate both outcomes of up to three independent boolean constexpr flags. Every launch must match a proven variant with the same argument and output roles. Unsupported alternatives fail before writing. Widening a program index, lane range or verified length to int64 is accepted within the original int32 length bound. There is no general control-flow compiler, autotuning or cross-program barrier implementation.

## Triton row operations

One-dimensional grids can advance separate input and output pointers by the program ID times a checked row stride. The [planner](metalport/vector_plan.py) accepts masked pointwise operations with a common row width and a covering power-of-two block. Each tensor must be a matching 2D FP32, FP16 or BF16 matrix with unit column stride. The supplied row pitches must match storage, keep rows disjoint and fit signed 32-bit indexing. Distinct output parameters require independent storage. A parameter can be read and updated at the same checked offsets. The runtime accepts a power-of-two warp count up to 32 as a launch hint. It does not simulate NVIDIA warp execution.

A [Metal emitter](metalport/row_fusion.py) combines straight-line addition, subtraction, multiplication and clamps with small integer bounds. It limits the program to eight sources and 32 steps, with a contiguous destination at zero offset. Other validated operations and padded output rows use resident PyTorch operations. Masked lanes are omitted only for lane-independent arithmetic. Unsupported pointer updates, reductions and conditional row addressing remain outside this route. The [Liger test](PERFORMANCE.md#triton-row-arithmetic) covers a single operator module with isolated helper imports.

### Two-dimensional Triton grids

A second program index may select column tiles. The column index must be that ID times the block width plus the lane. Both load and store masks must use the same column expression, with a strict upper bound on the row width. The launch must cover exactly the indicated rows and column tiles. The checked subset also handles runtime FP32 multipliers, a pure sigmoid-product helper, dtype casts and multiple trailing stores. Results are staged before in-place updates. [SwiGLU checks](PERFORMANCE.md#tiled-triton-swiglu) exercise the resident tensor implementation. Arbitrary device functions and general Triton control flow are still unsupported.

## Generated tensor bindings

The [bounded wrapper parser](metalport/cuda_binding.py) can also infer a single tensor function from a declaration and a CUDA source string with `load_inline(functions=[...])`, or one C++ binding and one CUDA file with `load`. The [checked grammar](validation/round33/fixtures.py) also accepts the [bounded shared tile](validation/round44/fixtures.py) when the inferred block matches its declared width. Inputs are same-shape contiguous MPS FP32 tensors. Pointwise wrappers allocate an output like the first input, derive the length from it, use a proven one-dimensional launch and return that output. Default flags, -O2 and -O3 are accepted. The generated route does not execute native build code. More complex bindings still need separate review.

The [compact output forms](validation/round47/fixtures.py) use a checked block reduction. The wrapper derives an integer length from the first input, allocates `torch::empty({groups}, x.options())` and launches exactly that many blocks. The allocation and grid must independently match the input length divided by the static tile width, rounded up. Inline expressions and named sizes are supported. Kernels without a length require complete blocks. The output is a flat vector even for a multidimensional input. Both source orders work for one C++ and one CUDA file.

## Video interpolation and checkpoints

In inference sessions, direct functional grid sampling calls in project code can use a [Metal forward kernel](metalport/grid_adjoint.metal) on nonempty 4D MPS FP32 images and XY grids. It handles bilinear and nearest sampling, both alignments and zero, border and reflection padding. Inputs must be finite and fit signed 32-bit indexing. Spatial input extents are at most 2²⁰ and reflection coordinates must have magnitude at most 128. Logical layout and storage offsets are normalized before sampling. This avoids incorrect native results seen with channels-last data in PyTorch 2.9.1 on M5. The training adapter remains separate.

For an immediate `model.load_state_dict(torch.load(path))` or a single literal string lookup inside the same call, the [loader](metalport/placement.py) can keep CUDA device-zero tensors on CPU when the receiving module already uses ordinary CPU parameters and copy semantics. Explicit mappings, assignment options, custom loaders, load hooks, extra state and device-resident targets stay outside the optimization. It does not change pickle policy. The [AMT-S benchmark](validation/round47/README.md) separately provides a temporary alias for one legacy OrderedDict spelling after digest verification.

## Quantized checkpoint subset

The [local bitsandbytes adapter](metalport/quantized.py) routes direct imports of `QuantState`, `dequantize_4bit` and `int8_vectorwise_dequant` from `bitsandbytes.functional`. Load a single linear projection with `metalport.quantized.load_linear(state, prefix, device="mps", threshold=3.)` inside a session. The prefix omits the final weight suffix. Use an explicit CPU tensor mapping. Packed FP4 and NF4 use two values per byte, high nibble first, a 16-value lookup table and FP32 scales or nested 256-element scale groups. The adapter decodes the matrix once to the declared floating type. INT8 supports row weights with SCB statistics, FP32 activations and optional outlier correction. Products use FP32 arithmetic. The adapter does not implement the full bitsandbytes package, automatic Transformers loading, native low-bit GEMM, optimizers or training.

## Packed weight conversion

Use `metalport.packed.unpack_state_dict(state, layout="gptq-v1", group_size=128, device="mps")` inside an inference session for a CPU tensor mapping. The returned mapping contains decoded MPS FP32 matrices and preserves unrelated tensors on their original device. Load it strictly. Select the layout explicitly. GPTQ v1 uses stored zero minus one and a required g_idx vector. AWQ GEMM uses interleaved nibbles and direct zero points. Marlin supports the original symmetric B and s format with group size 128 or -1. Use `awq-gemm` or `marlin` for those layouts. GPTQ v2, arbitrary packed formats and compressed matrix multiplication remain unsupported. See the [checkpoint tests](PERFORMANCE.md#packed-qwen-projections).

## Paged and indexed attention

Use an int32 block table on the KV device and pages with a positive multiple of 256 tokens. Both varlen reads and cache appends resolve physical pages per sequence. Provide explicit lengths and use -1 for unused page slots. Shared read-only prefixes are allowed. Appending requires exclusive ownership of each touched page in the supplied table. The caller must include all reservations and avoid concurrent writes. Do not combine page tables with cache batch remapping.

Cache appends accept paired rotary cosine and sine tables with a rotated width divisible by 16. Both interleaved and split layouts are supported. Keys use sequential positions. Queries advance when causal or local. Arithmetic widens to FP32. Separately, `metalport.attention.block_sparse_attention` accepts batch-major CSR query rows with distinct key block IDs and a shared head mask. Empty rows return zeros. The [performance report](PERFORMANCE.md#paged-and-sparse-attention) includes the measured costs.

## Indexed reductions

Direct imports of `scatter`, `scatter_add`, `scatter_sum` and `scatter_mean` from torch_scatter accept FP32 sources, one shared int64 index vector and one reduction axis. Optional contiguous destination tensors must own independent storage. Bounds checks synchronize on the host. Sums use atomic addition by default. Means and deterministic sums use sorted groups with a fixed reduction order. The existing bilinear splat rejects deterministic mode. This does not provide general atomic instructions, min/max reductions or a complete sparse framework.

## Queue dependencies and memory

MetalPort routes [untimed events](metalport/events.py) from CUDA callers under the project root to the actual MPS default queue. Both stream getters return that one queue. Record an event before waiting on it. A handle belongs to its active session. See [timing pairs](#timing-pairs-on-the-default-queue) for measured intervals. IPC handles, external streams and concurrent queues remain unsupported.

The checked `torch.cuda.memory_allocated()` calls read live MPS tensor bytes. Peak and reserved memory calls in this subset raise an explicit error. Driver allocations, tensor allocations and a sampled high-water mark have different meanings. No CUDA allocator, pinned pool or asynchronous transfer semantics are implied. [Tests and limitations](PERFORMANCE.md#default-queue-and-interchange).

## Scaled FP8 arithmetic

Under the project root, explicit `torch._scaled_mm` calls accept a contiguous FP8 matrix and the transpose of contiguous FP8 weights. Choose E4M3FN or E5M2 for each operand. Supply scalar FP32 scales or one column of scales for input rows and one row of scales for output columns. Choose FP32, FP16 or BF16 output explicitly. A one-dimensional bias must match that output dtype. Disable autocast. Fast accumulation and output scaling are unsupported. This [implementation](metalport/fp8.py) decodes into FP32, multiplies and applies scales. Existing dense models keep their precision. See [speed and storage](PERFORMANCE.md#fp8-arithmetic-versus-dense-projections).

## Experimental training

With `use_compiler()` and `metalport.training.enable("mps", root=...)`, supported FlashAttention imports can run first-order backward on Q/K/V, including packed and variable-length calls. [Tests](tests/test_attention_transfer.py) cover grouped heads, windows, fixed batch-specific ALiBi, softcapping, post-cap bias gradients and dropout refusal. The default path requires zero attention dropout and explicit dtypes. [Opt-in training](benchmarks/field/ORDERED.md#eight-new-checkpoints) with `attention_math=True` supports bounded dropout, differentiable tensor score functions and higher derivatives using MPS operations. Mutable KV caches remain inference-only. See the [pretrained gradient comparisons](benchmarks/field/TRANSFER.md#attention).

The ordinary entry point keeps inference mode. For reviewed, single-device training code, use a fresh process and import the caller inside a separate [training session](metalport/training.py).

```python
from metalport import training

with training.enable("mps", root="my_project", placement="source"):
    from my_project import train
    train.main()
```

This provides PyTorch autograd, device redirection, selected runtime calls and an FP32 first derivative for corner-aligned bilinear border sampling. Input gradients use atomic accumulation and reject deterministic mode. Other sampling contracts use PyTorch directly. Do not rely on inference-only adapters in a training graph. The loader rejects unreviewed transformations for newly imported project code. It cannot audit preloaded or external dependencies. [Validation](PERFORMANCE.md#single-device-training) covers AdamW, FP32 and BF16 autocast on a small regression problem. No general backward coverage, gradient scaling, FP8 training or distributed training claim.

## Short query layout

On this M5, PyTorch 2.9.1 can return incorrect FP32 attention for short noncontiguous queries. The [guard](metalport/sdpa_layout.py) materializes only a noncontiguous four-dimensional MPS query with one to eight positions. Keys, values, masks, scale and the native attention operator stay unchanged.

Dynamic placement handles calls from dependencies. Source placement redirects direct calls inside the transformed project. To include external packages such as Transformers in source placement, use `metalport.enable("mps", root=project, placement="source", external_sdpa=True)`. This adds a thread-local TorchFunctionMode during the session and can add Python dispatch overhead. [SAM 2.1](PERFORMANCE.md#sam-21-image-segmentation) exercises that case.

## Legacy Gaussian rasterization

The [local adapter](metalport/raster.py) recognizes `GaussianRasterizationSettings` and `GaussianRasterizer` from `diff_gaussian_rasterization`. It returns a CHW image and int32 screen radii. Supply a centered positive-Z perspective transform, a rigid row-vector view, matching camera center, FP32 positions, opacity, positive scales, unit WXYZ rotations, background and SH coefficients of degree zero or one. The screen-space input is a placeholder. Camera and input validation synchronize to the host.

The [Metal compositor](metalport/gaussian.metal) uses its own tile coverage and threshold rules. No equivalence to a specific CUDA binary is claimed. Precomputed colors or covariance, off-axis cameras, debug or prefiltered modes, extra depth outputs, backward and the separate gsplat API are outside this adapter. See [tests](tests/test_raster.py) and [measurements](PERFORMANCE.md#splatter-image-gaussian-rendering).


## Constant vector padding

The local [padding helper](metalport/padding.py) handles directly imported project calls to PyTorch functional constant padding, torch.constant_pad_nd and the masked Triton vector planner. It concatenates independent fill buffers to one-dimensional FP32, FP16 and BF16 MPS inputs during inference. Negative bounds crop the selected vector before concatenation. [Mixed padding and cropping](validation/round81/README.md) checks cover both APIs. Other ranks, gradient-enabled calls and other modes retain native behavior. There is no global patch to PyTorch. See [large vector checks](PERFORMANCE.md#partial-cuda-blocks-and-vector-padding).

### Single-request FlashInfer attention

The [shared adapter](metalport/infer_attention.py) maps the top-level functions and named imports from [prefill](https://docs.flashinfer.ai/generated/flashinfer.prefill.single_prefill_with_kv_cache.html) and [decode](https://docs.flashinfer.ai/generated/flashinfer.decode.single_decode_with_kv_cache.html). Queries are time × heads × width for prefill and heads × width for decode. K and V accept NHD or HND. Use a nonempty contiguous sequence of positions, an integer head ratio and a common FP32, FP16 or BF16 dtype. The cache may be strided and stays read-only. For cached attention the caller supplies the complete KV sequence, including the new positions. Unpositioned cross-attention permits an independent query length longer than the context. Rotary, causal and windowed suffix positions must fit within the KV length.

Causal and left-window bounds align to the suffix. An unpacked boolean mask replaces causal masking, with true for a participating key. A left window can further narrow the mask. Empty rows return zero. Llama rotary encoding uses split halves in FP32. Grouped decode, explicit masks and different value widths use grouped FP32 scores and products without duplicating the KV heads. Other dense cases use the existing FlashAttention adapter. Output is cast to the query dtype. See [split attention](#flashinfer-split-attention) for LSE returns. For ALiBi see [single-request bias](#single-request-bias). Quantized KV caches, forced backends, tensor-core requests and FP16 score reduction are rejected. These functions do not install FlashInfer or provide its batched serving runtime.

### Multi-file CUDA bindings

The [file loader](metalport/extension_ops.py) accepts one explicit PyBind11 binding unit and two through eight independent CUDA translation units. Each CUDA file must contain one supported FP32 kernel and its tensor wrapper. Every declaration, definition and export must match exactly once. Python aliases are permitted. File order does not control dispatch. [Resolution](metalport/cuda_binding.py) checks the complete symbol set and the same allocation, launch, argument and flag rules as the single-pair path before returning any callable. Only default compilation and -O2 or -O3 are accepted. Additional headers, cross-unit calls, arbitrary compiler flags, unverified layouts, overloads and general C++ linking remain outside this subset.

### Wan 2.2 text pipeline

[Wan 2.2 TI2V 5B](PERFORMANCE.md#wan-22-ti2v-5b-text-inference) runs in both placements with precomputed text embeddings. Only the caller uses CUDA device placement. The unchanged Diffusers pipeline handles generation. Both modes match native MPS for the short numerical check. Guided samples show visible artifacts, so this model is still under review. Image conditioning, other variants and HD quality are unverified.


### Packed single-request masks

The [packbits API](https://docs.flashinfer.ai/generated/flashinfer.quantization.packbits.html) accepts a flat boolean input with either bit order. For prefill, use a flat uint8 array with the exact packed length. The [mask layout](https://docs.flashinfer.ai/tutorials/kv_layout.html) concatenates rows before little-endian bit packing. A valid packed mask takes precedence over an unpacked one. The [adapter](metalport/infer_attention.py) expands only the current query tile, handles offsets inside a byte and ignores padding bits. Segmented packing and paged requests are outside this path.

### CUDA grid-stride loops

[Lowering](metalport/cuda_subset.py) accepts one bounded FP32 elementwise loop with a signed int index initialized either immediately before the loop or inside it. The index starts at the global one-dimensional CUDA lane and advances by the product of block width and grid width. The guard must be a strict upper bound on the same index. Only proven same-element reads, local expressions and a single separate output store are accepted.

For any positive stride, every valid element belongs to exactly one original lane and iteration. No accepted body can observe a lane identifier, change the index, share memory or depend on another iteration. Metal therefore uses a direct, guarded assignment per element. [Launch checks](metalport/cuda_launch.py) reject overlapping buffers, a different length or possible signed overflow on the final CUDA increment. Other kernel classes retain their original launch constraints.

### LTX-Video text pipeline

The [pretrained LTX-Video test](validation/round57/README.md) keeps the original Diffusers pipeline and checkpoints intact. A standalone CPU step runs T5-XXL and saves text embeddings and masks before any GPU trials. A small deployment caller then places the transformer, VAE and inputs through CUDA requests. Source and dynamic modes both run the denoiser and decoder on MPS with implicit fallback disabled. This covers the pinned 2B text pipeline. Image conditioning, LoRA, upscaling, other LTX versions and the full resolution range remain unverified.

### Two-rank CPU and MPS sharding

[The opt-in GatedMLPShard](metalport/sharding.py) partitions a bias-free SiLU-gated feed-forward layer from a safetensors file. Pass the same checkpoint and the gate, up and down key names in that order on every rank. It supports FP32, FP16 and BF16 stored matrices, materialized locally as FP32. The gate and up matrices split by rows and the down projection splits by columns. Each rank hashes the full file to reject inconsistent inputs, even though only slices are materialized. Use an immutable file and install safetensors for this path.

For block-scaled E4M3FN or E5M2, pass `scale_names=(gate_scale, up_scale, down_scale)` with the three FP32 multiplicative scale keys and `block_size=128` for 128 × 128 tiles. Each scale grid must cover its entire matrix. All ranks must agree on these keys and the tile size. The loader decodes only the local slices to FP32, including partial tiles on either edge. A key suffix alone cannot establish whether a checkpoint stores scales or reciprocals. Verify the convention before using this option. The [pretrained expert test](validation/round61/README.md) demonstrates the explicit setup.

Initialize the default Gloo process group explicitly with a finite timeout. All ranks must call the constructor and each forward in order. Rank zero supplies an FP32 matrix on its local device. Other ranks call the shard without inputs. Broadcast and all-reduce use CPU buffers. Each rank receives a replicated result on its own device. The adapter validates rank agreement and reports a failed local calculation before summing. A missing worker can stall until the group timeout. Destroy the group after a transport error.

[Two local ranks](validation/round59/README.md) used CPU and MPS on one Mac. The generation harness selects one partitioned layer explicitly. MetalPort does not silently redirect NCCL traffic or partition arbitrary model code. Peer GPU transfers, a second accelerator, remote hosts and whole-model sharded loading remain unverified.

### FLUX.2 Klein inference setup

The [4B text-to-image harness](validation/round60/README.md) uses the distilled Klein checkpoint. The original Qwen3 prompt encoder runs in a separate process on CPU, with its chat template and hidden-state selection. The CUDA-facing deployment script places the BF16 transformer, VAE, prompt embeddings and starting latent on MPS. The unmodified Diffusers 0.37.1 pipeline handles the four-step image generation. This scope excludes FLUX.1, the 9B checkpoint, image editing, adapters, quantization and training.

### Loading scaled blocks and caches

`metalport.diffusion.load_block` accepts two optional declarations for an eval-mode template on the meta device. Use `fp8_specs={"proj.weight": ("proj.scale", "block", 128)}` for multiplicative FP32 scales. Names are relative to the supplied prefix. The loader rejects implicit FP8 casts. Declare nonpersistent cache names with `zero_buffers=("attn.kv_cache", "attn.pe_cache")` only when zero initialization is valid. Each load creates fresh storage. A persistent buffer still requires a checkpoint value. Missing or extra cache declarations fail.

The [DeepSeek-V3 block test](validation/round62/README.md) uses these options with both original attention implementations. Checkpoint name mapping and choice of expert subset remain explicit in the test caller.

### Dynamic shared-memory tiles

The CUDA subset accepts a single leading `extern __shared__ float tile[]` in verified one-dimensional kernels. Pass exactly four bytes per thread via `shared_mem`. The launch checker specializes Metal threadgroup storage to the actual width. Reductions must start at half the block width, use a power of two from 2 to 1,024, and synchronize every lane at each level. Pointwise neighbors can use non-power-of-two widths. The existing bounds, fill, alias and barrier requirements still apply.

The [tensor wrapper parser](metalport/cuda_binding.py) accepts a checked third launch argument for these kernels. Compact reduction wrappers declare a literal thread count and multiply that count by `sizeof(float)`. The pointwise form uses a literal width times `sizeof(float)`. Multiple dynamic arrays, arbitrary byte arithmetic, unproved pointer offsets and custom streams remain outside this path.

### Packed Triton rows

The row planner accepts two adjacent equal-width segments within each row. The second address must add exactly the masked compile-time width. Each packed pointer must use both halves in each access direction. MetalPort validates the double width, each pitch, index range, launch coverage, device and dtype before writing. One input and its packed destination may be the identical tensor object. Aliased views and collisions between outputs fail.

For aligned contiguous storage with zero offset, [Metal code generation](metalport/row_fusion.py) can fuse bounded loads, FP32 promotion, sigmoid, arithmetic, casts and trailing stores. All loads precede stores within each lane. Checked layouts and operations outside the shader subset keep the staged tensor implementation. [Tests](tests/test_packed_rows.py) cover padded rows, in-place swaps and invalid spans. The [pretrained Qwen comparison](validation/round64/README.md) uses an explicit test module to combine two projections. The library does not repack arbitrary transformers automatically.

### Paged cache operators

MetalPort routes calls from checked Python source to four [vLLM v0.11.0 custom-op wrappers](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/_custom_ops.py) within a CPU or MPS session. It checks the actual Torch namespace and leaves the global registry untouched. The [local adapter](metalport/paged_ops.py) implements these specific calls.

- `reshape_and_cache` writes packed 16-byte key vectors and transposed values. `reshape_and_cache_flash` writes contiguous pages in token, head, channel order. Both accept unquantized FP32, FP16 or BF16, integer slots on the same device, and page widths of 8, 16 or 32. A slot of −1 skips a padded input. Duplicate active slots, aliasing writes and out-of-bounds indices fail before mutation.
- `paged_attention_v1` supports single-rank dense decoding, grouped heads and optional FP32 ALiBi slopes. It checks all active page IDs and logical lengths before accessing storage. The [direct Metal kernel](metalport/paged_ops.metal) reads up to 2,048 positions per sequence. Longer contexts and offset outputs use the checked PyTorch implementation. Metadata validation reads small index tensors on the host. The adapter requires the unquantized auto format. It does not implement FP8 KV caching, sparse attention or the vLLM scheduler.

- [paged_attention_v2](#partitioned-attention-with-paged-caches) writes partition statistics and partial vectors for the dense grouped layout.

### Short-query MPS attention

In inference, checked SDPA promotes matching three-dimensional short-query tensors to a four-dimensional call with a singleton batch. For unmasked noncausal FP16 and BF16 calls with one to eight query positions and at least 1,024 keys, the [guard](metalport/sdpa_layout.py) supplies one all-valid boolean row. This avoids a large error reproduced in one MPS 2.9.1 allocation sequence. The threshold is a conservative implementation choice. Exact triggering conditions remain unknown. The all-valid mask guard leaves existing masks, dropout, causal requests and GQA calls alone. A separate [grouped decode path](#dense-grouped-query-decode) handles eligible GQA calls. For calls in external dependencies, source placement needs `external_sdpa=True`. See [tests](tests/test_sdpa_layout.py) and [measurements](PERFORMANCE.md#paged-cache-and-short-query-attention).

### Default queue contexts and storage lifetime

Inside checked local Python source, `torch.cuda.stream` accepts this session's current or default MPS queue. Passing `None` leaves the context unchanged. A [tensor lifetime call](https://docs.pytorch.org/docs/2.9/generated/torch.Tensor.record_stream.html) on the same queue retains the underlying MPS storage, including a view's backing allocation. A real MPS event marks the preceding work. Completed entries are collected at the next retain, live-allocation check or cache cleanup. Synchronizing the queue or leaving the session drains remaining references. Other methods named record_stream retain their original behavior.

The default configuration covers one ordered MPS queue and plain tensor method calls from transformed source. No extra stream is created. Cross-session selectors, CPU storage and foreign queues are rejected. For independent MPS streams and pinned transfers see [native queues](#native-queues-and-allocator). Unrestricted event reuse and overlapping copy engines remain unverified. [Transfer and lifetime results](PERFORMANCE.md#default-queue-lifetimes)

### Demand loading for routed experts

The [expert loader](metalport/experts.py) accepts an eval meta block with a named PyTorch ModuleList. It materializes the rest of the block normally. The original routing code calls each selected expert by integer index. The first call reads its weights and a least recently used cache retains up to the chosen number of experts. The bank evicts before reading a miss. A missing checkpoint raises an error even if the bank already has a usable expert of the same shape.

```python
from metalport.experts import load_expert_block

with torch.inference_mode():
    block = load_expert_block(
        meta_block, read_shared_tensor, "layers.3.", "mps", torch.float32,
        path="ffn.experts", read_expert=read_expert, capacity=8,
        expert_specs=expert_specs, fp8_specs=shared_specs,
        zero_buffers=("attn.kv_cache", "attn.pe_cache"),
    )
    bank = block.ffn.experts
```

The caller supplies the path and checkpoint readers. The first reader accepts a prefixed tensor name. The second accepts one integer and returns all the expert's CPU tensors under local state names, including any separate scale tensors. The two optional FP8 mappings follow the existing block loader contract. Set the capacity in experts. The bound excludes shared weights, input storage, loader temporaries, queued GPU work and allocator reserves. The [validation caller](validation/round68/measure.py) shows a complete mapping.

Use one bank per serial inference worker and fixed checkpoint. Experts must be stateless, take one tensor, and return a tensor with the same dtype and placement. The bank exposes indexed calls, resident indices, logical parameter bytes, hit and miss counts, eviction count and a clear method. Training, retargeting, state dict export and reloading are rejected. Materialized experts are private to the cache and excluded from ordinary parameter traversal. Models that iterate parameters, inspect expert submodules, mutate expert state or use packed expert tensors need other integration. This is an opt-in loader. [Layer measurements](PERFORMANCE.md#deepseek-v3-and-r1-expert-residency) · [Boundary tests](tests/test_expert_bank.py)

### Three-axis CUDA launch geometry

The [CUDA parser](metalport/cuda_subset.py) now accepts a guarded FP32 assignment on a three-dimensional grid. Each coordinate must come from the corresponding block, block width and thread coordinate. The three bounds must use distinct trailing int32 extents. The accepted guards either test every coordinate with a strict upper bound or return early when any coordinate reaches its bound.

For example, both `(z * height + y) * width + x` and `x + width * (y + height * z)` access the same packed volume. The compiler expands sums and products into coordinate and stride terms, then matches the complete result against a finite set of layouts. A read may use one, two or three axes in any order. Each input has one layout. A store must include all three axes exactly once. This permits broadcasting a per-channel bias or a spatial mask without allowing overlapping stores.

The [launcher](metalport/cuda_launch.py) checks the exact grid, positive dimensions, signed index limits, device, dtype, contiguity, per-buffer lengths and separate output storage before dispatch. It accepts at most 1,024 lanes per block, 64 in its third axis and 65,535 grid blocks on each of the last two axes. Metal receives a three-dimensional thread position and a bounds check ahead of every access. Pitched storage, general pointer arithmetic, shared memory in this path, arbitrary CUDA C++ and CUDA device parity remain open. [Negative and layout tests](tests/test_cuda_volume.py) · [Measurements](PERFORMANCE.md#three-axis-cuda-launches)

### Explicit row pitches

The CUDA source subset accepts guarded 2D FP32 pointwise kernels using one to four extra trailing int32 parameters for row pitches. For example, a transpose may read `src[row * src_pitch + col]` and write `dst[col * dst_pitch + row]`. The checker identifies width and height from their guards and requires each extra integer to participate in a proven access. Several buffers may share a pitch.

The launch must provide contiguous physical storage for every row including its trailing padding. Pitches count float elements. They must cover the corresponding logical width and the product of pitch and row count must fit signed indexing. Offsets into a larger allocation are supported. A nonzero-offset padded destination is copied with its original contents before the kernel and copied back afterward. Padding is never used as a logical input. Byte pitches, arbitrary tensor strides, negative strides and multiple shared arrays are outside this path. [Tests](tests/test_cuda_pitch.py) · [Measurements](PERFORMANCE.md#pitched-cuda-buffers)

### Literal Triton loops and multidimensional CUDA wrappers

The checker can unroll one to sixteen iterations of a literal `tl.static_range` with up to eight top-level statements per iteration and a bounded vector plan. It rejects data-dependent iteration, nested loops, loads or stores in the loop body and reductions on this route. Contiguous FP32 inputs with independent output storage can fuse short arithmetic chains into one Metal dispatch. Offset views use temporary buffers. Other supported cases retain the staged tensor path. [Guard tests](tests/test_compiler.py)

The inline extension parser also accepts checked packed two- and three-dimensional tensor wrappers that allocate an empty_like result and compute a ceiling-divided dim3 grid from tensor sizes. The runtime validates the wrapper, kernel, sizes and actual tensor layouts before dispatch. A dynamic source string still requires review. MetalPort never builds arbitrary host code here. [Results](PERFORMANCE.md#literal-loops-and-dim3-wrappers)

### Two-output Triton RMS normalization

The [row checker](metalport/rms_plan.py) recognizes operations and data flow in two RMS forward patterns. Standard RMS casts the normalized input before multiplying. The offset variant multiplies by one plus the weight in FP32. Both write FP32 reciprocal RMS values as a second output. A 128-thread Metal group handles each packed row. Explicit tensor operations handle validated row padding and offsets on the input device.

The fast path requires independent storage, matching FP32, FP16 or BF16 values and weights, a finite positive normal epsilon, one program per nonempty row and a covering power-of-two block of at most 65,536 elements. Wide-index flags are accepted only within the checked signed indexing range. Mismatched strides, overlapping rows and unsupported expressions are rejected. Backward kernels and general Triton compilation remain open. [Tests](tests/test_row_rms.py) · [Measurements](PERFORMANCE.md#translated-rms-on-qwen)

### Native Apple inference paths

[Unsloth](validation/round73/README.md) selected MLX for its Python loader. [vLLM Metal](validation/round74/README.md) selected the Apple platform plugin in an isolated environment. Both ran a short single-request Qwen test while MetalPort was enabled. Users who already have a native backend can run these particular paths directly. These tests cover coexistence with MetalPort. They give no assurance about CUDA engine translation, serving, fine-tuning, quantization or other models. [Measurements](PERFORMANCE.md#native-apple-inference-on-qwen)

### Partitioned attention with paged caches

The vLLM v2 operator accepts the same checked dense grouped layouts as v1 and writes the caller's partition sums, maximum logits and temporary values. Each partition covers up to 512 positions. The Metal kernel reads shuffled physical pages directly, applies optional ALiBi using full sequence positions and leaves inactive scratch slots untouched. A second dispatch combines partial outputs on a common logit scale. A single partition writes the final result directly.

Scratch buffers must be disjoint from inputs, each other and the output. FP32 sums and maxima have shape [batch, heads, ceil(max length / 512)]. Temporary vectors append the head dimension and match query precision. The checked tensor path handles storage offsets in output buffers. Quantized pages, sparse blocks and multiple ranks remain outside this route. [Tests](tests/test_partition.py) · [Measurements](PERFORMANCE.md#partitioned-cache-decoding)

### Timing pairs on the default queue

Use two fresh local CUDA timing events, record each once in order, synchronize and call `start.elapsed_time(end)`. MetalPort reads the native MPS result in milliseconds once and caches it on the end marker. PyTorch's [MPS event implementation](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/mps/MPSEvent.mm) consumes the end notification during elapsed time measurement. A second direct native read stalled in a [bounded subprocess](validation/round75/watch.py).

Timed synchronization drains the default MPS queue. Repeated reads of the same pair return the original value. After a successful read, the same two handles can be recorded again. Each gets a fresh native marker and the cached duration is cleared. An untimed event synchronization also releases completed retained storage. See [repeated timing](PERFORMANCE.md#repeated-timing-and-storage-release). A second start for a consumed end, premature reuse, an incomplete pair, crossed sessions and unresolved native timestamps raise an error. Failed reads consume the marker as well. This route does not emulate independent queues or graph timing. [Tests](tests/test_events.py) · [Performance](PERFORMANCE.md#default-queue-timing-pairs)

### Verified host pinning

On MPS, transformed tensor pin_memory and is_pinned calls can name CUDA device zero. For a pin allocation MetalPort first tests the installed host allocator and then checks the actual result for CPU placement and a positive native is_pinned query. Checked factory calls include torch.empty with pin_memory enabled. On the local PyTorch 2.9.1 build the allocator probe produced an unpinned MPS tensor. The checked path raises an explicit error on this build. The isolated 2.14.0 build passed. No simulated pin or silent pageable substitution is used. [Transfer cases](PERFORMANCE.md#pinned-host-transfers)

### Multiple static shared arrays

The CUDA subset can stage up to four independent static FP32 arrays in a single one-dimensional thread block. Each allocation must have the same literal extent as the block, up to 1,024 lanes. In a single phase every array receives one write per lane before an unconditional barrier. Stores may arrive in any declaration order. A partial block needs explicit padding for each initial load. See [multiple phases](#uniform-shared-memory-phases) for later writes. Subsequent reads can select the same, reversed or cyclic next lane. The checker rejects duplicate initialization, pre-barrier shared reads, conflicting sizes and multiple arrays in a reduction or dynamic allocation.

The CUDA pointer spelling `__restrict__` is accepted on checked FP32 parameters. Independent output storage remains mandatory. Input text is parsed to numeric operations. No arbitrary qualifier is copied into a shader. [Boundary tests](tests/test_cuda_tiles.py) · [Workloads](validation/round79/README.md)

### Wan 2.2 text inference with Euler

The [verified harness](validation/round82/README.md) explicitly passes a FlowMatchEulerDiscreteScheduler with 1,000 training timesteps and shift 5 to the original Diffusers WanPipeline. It separates CPU prompt encoding, MPS denoising and FP32 MPS decoding into processes to bound memory. It does not replace the scheduler in user programs. The short TI2V 5B generation passed with native MPS and both MetalPort placements producing identical latent bytes. [Scope and measurements](PERFORMANCE.md#wan-22-with-flow-match-euler)

### HunyuanVideo storage preflight

The original 480p checkpoint needs 53.37 GB of weights. Replacing just the transformer with the [5.09 GB Q4_K_M candidate](validation/round83/README.md) would reduce that to 25.15 GB before caches and scratch space. Its 1,361 tensor records include 220 fused QKV tensors. Splitting those shapes into three yields the same shape counts as all 1,801 Diffusers parameters. This is [header evidence](evidence/round83/results.json) only. Neither key mapping nor numerical equivalence has been verified.

### GGUF Q4_K and Q5_K unpacking

A direct call to dequantize_gguf_tensor from Diffusers 0.35.2 or 0.37.1 in transformed project code can unpack contiguous Q4_K and Q5_K MPS parameters in one [Metal dispatch](metalport/gguf_blocks.metal). The adapter verifies the callable and parameter class. Each row contains whole 256-element super-blocks. Output is FP16 with explicit intermediate rounding. Unrelated functions, other versions and other formats keep their existing behavior. The adapter does not patch Diffusers internals or change how its internal GGUFLinear calls resolve. This is an operator path. [Measured scope](PERFORMANCE.md#packed-hunyuanvideo-projections)

### Uniform shared memory phases

The one-dimensional FP32 CUDA source path accepts up to eight phases across two to four equal-sized static shared arrays. The first phase initializes at least one array, including a safe padding value for every inactive lane on bounded launches. Each later phase can read previously initialized arrays and write other arrays. A later barrier permits reuse of an earlier buffer, so two arrays can alternate roles. Every declared array must be initialized before the output phase.

The [checker](metalport/cuda_subset.py) requires distinct read and write sets within each intermediate phase. All lanes execute each barrier before the output bounds check. Conditional barriers, global memory reads in intermediate phases, same-phase dependencies, repeated destinations, divergent exits and dynamic multi-array storage are rejected. Each accepted sequence lowers to a single Metal kernel. [Boundary tests](tests/test_cuda_phases.py) · [Measurements](PERFORMANCE.md#multi-stage-shared-memory-kernels)

### Named launches and static branches

The [tensor binding parser](metalport/cuda_binding.py) can verify a one-dimensional empty_like wrapper with a named integer block width, a ceiling division by that same width and an optional named grid count. The width must agree with static shared storage. The wrapper can permute input pointers once each. Binding checks run before launch even when the source is supplied as a Python argument.

[Static Triton loops](metalport/vector_plan.py) can select register assignments by comparing the induction variable or its nonnegative remainder to a bounded integer literal. Both arms undergo structural checks. Nested and data-dependent branches remain unsupported. FP32 vector fusion accepts bounded multiples of 1/256, and stages offset views through separate contiguous buffers. Existing alias and precision checks still apply. [Tests](tests/test_static_geometry.py) · [Measurements](PERFORMANCE.md#named-launches-and-static-branches)

### Diffusers 0.37.1 block conversion

The shared unpack helper also passed on Diffusers 0.37.1. The [validation loader](validation/round87/weights.py) splits packed QKV rows and binds all 32 parameters of the original dual-stream block. [Mapping checks](validation/round87/mapping.py) match 1,361 packed entries to 1,801 target names and shapes across the full transformer. Sampled final modulation parameters require swapping scale and shift. The model-specific mapping stays in validation code. [Block comparisons](PERFORMANCE.md#hunyuanvideo-dual-stream-block)

### HunyuanVideo streaming scope

The [full transformer harness](validation/round88/measure.py) loads an unchanged upstream Diffusers transformer on the meta device and materializes one dual-stream block at a time. Forward hooks restore storage-free parameters after every block. All 1,801 destination entries are checked against the model before inference. The model-specific checkpoint conversion and lifetime management live in the harness. The runtime acceleration comes from a shared Metal path for Q4_K and Q5_K.

This covers the pretrained transformer on small synthetic latent and text inputs. A real prompt, repeated scheduler steps and VAE decoding remain open. It does not provide a general GGUF pipeline loader. [Measured scope](PERFORMANCE.md#streaming-the-hunyuanvideo-transformer)

### Streaming inference blocks

The [stream_blocks context manager](metalport/streaming.py) lets an inference loader supply the parameters of each block just before it runs. The caller builds separate evaluation blocks on the meta device and provides a function returning a complete local state dictionary for each index. The loader decides whether to read compressed device data or a file. The context manager validates the keys, tensor layouts, precision, placement and shapes. It synchronizes the target device, restores the original meta parameters after each forward and removes its hooks at context exit.

```python
import torch
from metalport.streaming import stream_blocks

with torch.inference_mode(), stream_blocks(blocks, load_block, device="mps"):
    output = model(**inputs)
```

Use this with an exclusively owned inference model. Shared parameters, persistent or nonpersistent buffers, nested execution, parallel requests and training are outside the contract. Restrict streaming to independent blocks and keep shared embeddings and caches outside the managed parameters. The caller owns persistent backing storage. Tests cover [missing shards, wrong states, failed forwards and cleanup](tests/test_streaming.py). Synchronization and repeated loading cost time. Streaming is useful when expanded weights are too large to keep resident.

### HunyuanVideo text to video

The [staged generation harness](validation/round89/README.md) uses the original HunyuanVideo 1.5 prompt and denoising pipeline and its matching VAE. It uses the [previously verified conversion](validation/round88/README.md) to bind a Q4_K_M transformer. Packed tensors remain on MPS, and each of the 54 dual-stream blocks expands to FP16 just before it runs. The upstream text encoder runs on CPU. The VAE runs on MPS in a separate process.

The case covers one short text-only prompt, reduced padding and a 384 × 224 output. It does not establish automatic conversion of arbitrary GGUF checkpoints, original FP32 quality, nominal 480p generation, a glyph prompt or image conditioning. [Measurements](PERFORMANCE.md#hunyuanvideo-text-to-video)

### Complete CUDA branch trees

The [CUDA source checker](metalport/cuda_subset.py) accepts FP32 if/else trees up to four decisions deep after a checked index guard or inside the existing grid-stride body. Each path must assign the same previously uninitialized local or the same final output element. A local becomes visible only after all paths have supplied a value. Predicates use the existing ordered comparison grammar. The compiler lowers validated trees to nested Metal selections and checks every read and both arms before launch.

Missing branches, self-references, extra writes, different output indices, conditional barriers and unproved reads fail preparation. Validation covers finite data on one-dimensional, grid-stride and packed plane layouts. General control flow and parity with a CUDA device remain open. [Tests](tests/test_cuda_branches.py) · [Measurements](PERFORMANCE.md#cuda-branch-tree-comparisons)

### Launch-selected Triton loop stops

A checked vector kernel with one top-level `tl.static_range` can now take a dedicated `tl.constexpr` stop. [Preparation](metalport/vector_plan.py) tries each integer stop from 1 through 16. Only nonempty ranges with up to 16 iterations, a valid register plan and consistent input and output roles enter the table. Start and stride must still be literal integers when supplied. One argument cannot control both the block size and loop stop.

At [launch](metalport/vector.py) a Python integer selects the immutable plan before the grid callback or any write. Booleans, tensor bounds, out-of-range values and unproved specializations raise Unsupported. Register assignments and the existing induction comparisons are supported. See [feature flags](#triton-loops-with-feature-flags) for conditional updates. Nested loops, loads or stores in the body, reductions and data-dependent trip counts remain outside this path. [Boundary tests](tests/test_counted_vector.py) · [M5 measurements](PERFORMANCE.md#launch-selected-triton-loop-stops)

### Scalar arguments in tensor bindings

[Checked wrappers](metalport/cuda_binding.py) accept up to eight named inputs, including at least one contiguous MPS FP32 tensor. A C++ float can receive a finite Python float within FP32 range or a finite NumPy float32. Python values round to FP32. The device call must use each declared argument exactly once in a compatible slot. The first tensor defines the result shape for empty_like. Both binding styles and packed dim3 launches share the checks. [Tests](tests/test_cuda_binding_scalars.py) cover mismatched declarations, duplicate arguments and invalid scalar values. No implicit conversion from boolean, tensor, string or integer.

### FlashInfer split attention

For single-request prefill or decode, return_lse=True returns the output and FP32 base-two log normalizers per query head. [FlashInfer state arithmetic](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/attention/state.cuh) uses base two. Empty mask rows return zero values and negative infinity. The [cascade interfaces](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/cascade.py) merge disjoint partitions of the same attention request. The caller must preserve positions and scaling. Use token × head × width values for merge_state and merge_state_in_place. For merge_states, insert a segment dimension after the token dimension. The in-place form needs independent contiguous destinations and permits one boolean mask entry per token. MPS uses a [pair kernel](metalport/infer_attention.metal) for contiguous, zero-offset inputs with supported precision and a shader compiler. Other layouts use grouped PyTorch operations. [Validation](PERFORMANCE.md#flashinfer-split-cache-and-metal-merge) includes a pretrained Qwen test hook.

### Loading multiple gated layers

Use GatedMLPShard.load_many(path, layers, device) with one immutable safetensors file and the same ordered sequence of gate, up and down key triples on every Gloo rank. The [loader](metalport/sharding.py) hashes the file once per worker, checks file identity and metadata after slicing, and agrees on a digest of the ordered layers before returning them. The batch interface accepts dense FP32, FP16 or BF16 storage and requires distinct keys. Use the single-layer interface for block-scaled FP8. [All Qwen MLPs](PERFORMANCE.md#splitting-all-qwen-feed-forward-layers) were split explicitly, while attention, embeddings and the language head stayed local to rank zero.

### Triton loops with feature flags

The [vector planner](metalport/vector_plan.py) can combine a checked constexpr stop with up to two independent boolean constexpr arguments. Supported branches can select register updates before, inside or after one static loop. The planner checks up to 64 combinations and verifies a common input and output contract. Flags must be bool or integer zero or one. Invalid combinations stop before the grid callback and before writes. [Tests](tests/test_counted_vector.py) cover unsupported branches, invalid flag types and reuse of launch roles. This scope excludes data-dependent loop counts and nested feature branches.

### CuPy source modules

The [planner](metalport/cupy_plan.py) accepts a literal RawModule code keyword containing one to eight independent extern C global kernels. Each must pass the same source checks as RawKernel. One unsupported entry rejects the entire module. Use get_function with an exact exported name. Only default options or the single --std=c++17 option are accepted. Source may contain at most 32,768 ASCII characters and each kernel is limited to 8,192. Linked device functions, macros and globals are outside this source planner. File paths use the separate [module reader](benchmarks/field/BINARY.md).

A one-dimensional kernel may take the guarded int32 count in any argument position. By-value float and int parameters can be const. The compiler checks the count slot in the CUDA guard, generated Metal and tensor wrapper. Multi-axis programs still require trailing dimensions. [Tests](tests/test_raw_module.py) cover invalid modules, unsupported flags, bad count values and lookup failures.

### Native queues and allocator

With the tested macOS PyTorch 2.14.0 revision [08187d9](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/torch/csrc/mps/Module.cpp), opt in with `metalport.enable("mps", root=source_dir, native_streams=True)`. This requires the wheel headers and Apple command line tools. MetalPort compiles its own temporary [Objective-C++ bridge](metalport/queue_bridge.py) and places shared event markers on the selected MPS command queues. The bridge uses internal APIs and checks the revision. The installed 2.9.1 environment retains the single ordered queue.

Use normal priority, one thread, default entry and at most 32 worker wrappers per session. Use events for live completion and timing, and query a worker after leaving its context. Keep storage alive through the last consumer with record_stream. Queue switches, explicit waits, timed markers, nested exception recovery and storage release are exercised in [the test](validation/round98/queues.py). Overlapping submissions do not guarantee parallel GPU execution. Foreign handles, user-created CUDA memory pools, graph capture and stream priorities are outside this scope.

The allocator route reads the native allocated_bytes.all and reserved_bytes.all families including current, peak, allocated and freed bytes where available. It checks actual pinning and supports nonblocking copies on the verified build. Wait for completion before accessing a destination or mutating a source. Unsupported counters fail explicitly. See [memory and transfer results](PERFORMANCE.md#native-queues-and-held-out-kernels).

### Checked source units and tuning

Within a compatibility context call `ctx.load_aten(path)` before importing a local caller of `torch.ops.namespace.operation(...)`. The [parser](metalport/aten_binding.py) checks a complete CUDA registration unit, including contiguous inputs, allocation or output references and one-dimensional launches. The checked calls stay local to the context. This does not build a package or register a global operator. The CuPy route can reference eligible resident MPS tensors with copy=False and pass the current queue explicitly. See [callers](validation/round98/callers/raw98.py).

For pure FP32 pointwise programs the autotune route accepts one length key and one to eight distinct literal power-of-two widths from 32 through 512. Explicit warp counts must agree with the width. Each candidate runs three synchronized trials on scratch storage. Outputs must agree before a choice is cached. Entries are bounded to 32 keys. General Triton IR, arbitrary side effects, CUDA compiler flags and external streams remain open.

### Single-request bias

The FlashInfer prefill and decode routes accept ALIBI with [optional soft capping](#alibi-with-a-soft-cap). They derive [head slopes](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/utils.py) including non-power-of-two tails. The key term enters FP32 scores and the row constant is restored for base-two LSE using the [local query convention](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/attention/variants.cuh). See [independent checks](validation/round98/bias.py) for masking and empty rows.

### Multi-file scaled layers

GatedMLPShard.load_many accepts one checkpoint path or one per gate/up/down triple. Optional scale_layers gives a corresponding triple of scale names per file. Ranks check an ordered manifest before use. The [split expert test](validation/round98/routed.py) binds nine known modules for one cached token. Automatic routing of an entire sharded model on multiple accelerators remains open.

### Automatic source registration

A [standalone loader statement](validation/round99/callers/registration99.py) with literal is_python_module=False can now use one declaration file and one CUDA file without calling load_aten. It requires an active MPS inference context. The declaration unit may contain a checked dummy initializer, pointwise CPU definitions and matching registrations. Only the validated CUDA operations are routed. Schema names, input counts, scalar positions and mutable outputs must agree. The implementation never runs the CPU body or installs a shared library. Consumed library paths, custom compiler options, arbitrary C++ initializers, autograd registration and global dispatch are outside this path.

### Math in CUDA and Triton rows

The CUDA expression grammar now handles tanhf, expf, logf, fabsf, sqrtf, sinf and cosf with one FP32 argument. Each maps to a fixed Metal operation. The [RawKernel example](validation/round99/callers/unary99.py) uses literal keyword arguments, default backend spelling and the C++17 dialect. A static numeric program can compile ahead of launch. CUDA compiler logs, alternate backends, dynamic shared memory specialization before launch and arbitrary flags remain unsupported.

The row planner accepts a direct unshadowed Triton device tanh import or tl.math.tanh. For eligible plain rows the Metal emitter uses explicit per-buffer origins and pitches with bounds checked before launch. Both loads and intermediate casts precede the stores. Independent outputs cannot alias. This covers the two extracted Liger definitions and leaves package initialization and general Triton control flow open.

### ALiBi with a soft cap

For the [FlashInfer default variant](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/attention/variants.cuh), the bias uses key index minus local query index. Scaling occurs in the ALiBi transform and again in the pre-tanh factor. The [Metal transform](metalport/infer_attention.metal) works in place on FP32 score tiles, before masking. This scope excludes alternate vendor implementations. [Validation](validation/round99/capped.py) uses an independent dense implementation of that formula. No CUDA hardware comparison was available.

### Distributed routing and stage ownership

[RoutedMLPGroup](metalport/sharding.py) accepts the same mapping of nonnegative IDs to local GatedMLPShard objects on each rank. Workers enter group.run() while rank zero calls group.run(callback). The callback can use group(index, input) in any order and may make zero calls. Each rank checks the mapping against an ordered digest of the shard identities. A failed callback or unknown ID aborts the sequence. Work is serial. Every referenced shard must already be resident.

PipelineStage(path, stages, device) takes the complete list of key groups for a single safetensors file. Each rank checks the file digest and partition, then materializes only its own floating weights as FP32. All ranks call stage.run(fn, x) in the same order, with input only on rank zero. Each stage accepts and returns one FP32 batch × time × hidden tensor of identical shape. Intermediate states move via host Gloo collectives. Shape or communication failures invalidate the stage. Use finite timeouts and discard caches after failure. The [Qwen example](validation/round100/pipeline.py) owns the model-specific module construction and cache handling. Generic model partition discovery, concurrent microbatches, multi-accelerator transport and transparent recovery are outside the test.

### Rotary head pairs

The [pair planner](metalport/pair_plan.py) checks a two-dimensional program grid, an early bounds return, static masked column loops, a shared FP32 coefficient table, two independent head counts and two stores per pair. It derives the FMA sources and signs separately for each output. The [Metal implementation](metalport/pair_rows.py) accepts distinct contiguous MPS buffers in batch × time × head × width order, with even widths and FP32, FP16 or BF16 values. It checks the original strides and storage bounds, including nonzero offsets. Expressions with changed indexing or masks stay under review. [Tests](tests/test_pair_rows.py) include different formulas for the two groups.

For half-split rather than interleaved rotary embeddings, rotate_halves accepts FP32 MPS query and key tensors in batch × head × time × width order and full-width sine and cosine tables. It returns fresh tensors. This is an opt-in helper. The [Qwen transfer test](validation/round101/generate.py) uses a temporary test hook. It does not automatically replace every transformer implementation.

### Sectioned head pairs

The [section planner](metalport/pair_plan.py) checks three disjoint column masks, separate query and key head counts, paired half-width input loads and both directions of a compile-time branch. It derives each output sign from the source. The [Metal executor](metalport/pair_rows.py) accepts consecutive buffers with independent offsets for two head arrays and two FP32 coefficient tables of shape 3 × batch × time × width. Inputs use FP32, FP16 or BF16 and even head widths. The first two section widths determine the two boundaries, leaving the remainder to the last section. Empty sections are legal. Aliasing, invalid padded extents, other table dtypes and invalid dimensions are rejected. See [validation](validation/round102/README.md) for the exact scope.

### Fused vector math

The pointwise planner now accepts sine and cosine in the [Triton math namespace](https://github.com/triton-lang/triton/blob/main/python/triton/language/__init__.py) through tl.sin and tl.cos. FP32 programs of 6–32 checked steps can combine them with exponential, logarithm, square root, absolute value and arithmetic in one [Metal shader](metalport/row_fusion.py). Unsupported fusion layouts still use the validated tensor implementation on the selected device. The vector planner rejects changed masks and unproven addresses. [Numerical tests](tests/test_vector_math.py) include finite tails, negative inputs, NaNs and infinities.

### Batched paged decode

For the [FlashInfer batch decode wrapper](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/decode.py), use a contiguous MPS byte or FP32 workspace, NHD or HND layout, and the automatic backend. The [implementation](metalport/infer_paged.py) checks and snapshots int32 CSR page metadata on each plan. Reading metadata from the GPU synchronizes at planning. The [Metal kernel](metalport/infer_paged.metal) reads pages in place and uses threadgroup scratch. [Parallel decode](#parallel-paged-decode) can also allocate bounded FP32 partial results. It does not allocate a dense padded KV batch or write into the workspace. Page IDs may be shared between read-only requests.

Use one query per request, matched FP32, FP16 or BF16 Q/K/V, contiguous separate or packed pages, an integer head grouping ratio, head width up to 256, page width up to 1,024 and at most 32,768 visible keys per decode request in v0.18. The optional left window can select a suffix from a longer cache. Scale, soft cap, base-two log normalizers and independent output buffers are supported. Every request needs at least one live key. Replan after changing the page map. A failed plan invalidates the previous mapping. Position encoding inside the batch kernel, low-bit KV, custom backends, graph buffers and serving remain outside this test. [Results](PERFORMANCE.md#batched-decode-from-page-tables).

### Inline CUDA matrix wrappers

The [GPU MODE loader](validation/round105/README.md) exercises a C++-linkage CUDA definition and a direct launch in one translation unit. A checked inline wrapper can request `with_cuda=True` and supply a build directory. MetalPort generates the Metal kernel in memory and leaves the build directory untouched. Unrecognized flags, mixed declarations, extra side effects and unproved launch dimensions still fail validation. CuPy kernels looked up by name still require C linkage.

For packed 2D and 3D wrappers, the allocation and per-axis size reads can be interleaved. Tensor sizes may use `auto`, `const auto` or the existing integer forms. Each size must be read from the correct input dimension and pass the signed indexing and grid limits before narrowing. The shared CUDA parser also accepts the lane index before the block offset on each axis. It still rejects cross-axis arithmetic and incomplete tail guards.

### Guarded returns in elementwise kernels

A CUDA kernel can write its output and immediately return in a conditional arm before a final fallback store. The parser checks each destination, bounds, expression and nesting level against the existing complete-branch rules. This conversion is limited to independent elements. In a grid-stride loop, returning would skip subsequent elements. Shared-memory kernels also remain outside this conversion.

A Triton vector kernel can end a top-level `if FLAG` or `if not FLAG` with a bare return before the fallback statements. The flag must be a boolean constexpr specialization. Each selected path must pass the existing load, mask, store and argument checks. Unsupported specializations fail before writing. Per-lane return predicates, row pointer updates and returns inside loops are excluded. See [guard tests](tests/test_terminal_returns.py).

### Batched paged prefill

Import `BatchPrefillWithPagedKVCacheWrapper` from `flashinfer` or `flashinfer.prefill`. The [wrapper](metalport/infer_paged.py) uses the [batched decode](#batched-paged-decode) layouts, head limits and read-only Metal kernel. Supply `qo_indptr` before the three page metadata vectors. It is a contiguous int32 vector on CPU or MPS, beginning at zero with one strictly increasing endpoint per request. Concatenate up to 65,536 queries in request order. Plan once and reuse across layers that share the mapping. Planning reads metadata on the host. Plans save row offsets, visible prefix lengths, page indices and any supplied mask on MPS.

For a causal suffix of Q queries over K keys, zero-based query i sees the first K − Q + i + 1 keys. A left window limits that prefix to its last `window_left + 1` keys. Causal requests require Q ≤ K. Unmasked noncausal requests may have independent lengths. The [tests](tests/test_infer_paged.py) cover snapshots, invalid intervals, stale plans, aliasing and guards. For custom masks see the [mask layout](#custom-masks-on-paged-attention). Noncausal windows, unequal key and value widths, embedded position encoding and quantized caches remain unsupported. [Measurements](PERFORMANCE.md#prefill-from-page-tables).

### Guarded local assignments

The v0.17 [CUDA translator](metalport/cuda_subset.py) now accepts a comparison followed by one assignment to an initialized, mutable FP32 local. The optional else arm must write the same local. Plain assignment and `+=`, `-=` and `*=` use the previous value when reading the target. A missing else keeps that value. Later statements see the selected result while earlier copies retain their original values. Each update consumes one of the eight available local steps.

The [negative cases](tests/test_cuda_updates.py) include immutable targets, uninitialized reads, indexing beyond the current element, divergent destinations and extra statements. The [host checks](validation/round108/README.md) verify the emitted arithmetic only. The [separate M5 test](PERFORMANCE.md#guarded-activation-assignments-on-m5) checks both RawKernel and generated extension execution.

### Tiled row loops

The local [Triton planner](metalport/vector_plan.py) can collapse a final `range(0, width, block)` loop into pointwise operations on the active columns. The row ID selects the base pointers using explicit strides. Each iteration must create its own offsets and matching strict upper bound mask. One boolean constexpr, optionally negated, chooses between two assignments to the same variable. Both branches must pass the row checks and agree on buffer roles before the plan can run. The [launcher](metalport/vector.py) checks the boolean, row grid, pitches, width, block and storage aliases before dispatch.

The [tests](tests/test_row_loop.py) reject loop-carried reads, changed bounds, overlapping outputs, invalid grid dimensions and reductions across columns. One extracted upstream kernel passed the [M5 derivative tests](PERFORMANCE.md#liger-kl-derivative-on-m5). Full Liger loss execution remains open.

### Fused tiled row loops

For [checked tiled row loops](#tiled-row-loops), MetalPort now tries a [single Metal dispatch](metalport/row_fusion.py) on disjoint buffers. The shader handles contiguous rows or explicit row pitches and storage offsets. Exponential and negation require FP32 operands, including explicit promotion after an FP16 or BF16 load. Unsupported instruction sequences retain the existing checked tensor implementation. The [M5 comparison](PERFORMANCE.md#fusing-tiled-row-loops) checks output bytes, placement and sentinel padding.

### Custom masks on paged attention

For [batched paged prefill](#batched-paged-prefill), pass a contiguous flat boolean `custom_mask` on CPU or MPS to `plan`. Concatenate one query × key matrix per request in row-major order, without padding. Columns follow logical key positions even when two requests share physical pages. True permits a key. A mask replaces the causal flag and requires `window_left=-1`. Each request can have up to 4,096 keys.

For a single request, `packed_custom_mask` also accepts a flat uint8 vector. Pack the whole matrix in little-endian order across row boundaries. Packed input takes priority when both arguments are supplied. The default [planner](metalport/infer_paged.py) rejects prepacked batches with multiple requests because per-request byte alignment can differ from whole-batch packing. Use flat boolean masks or the explicit [segmented mask path](#segmented-mask-packing).

The plan takes its own copy, so changing a mask requires replanning. The [Metal kernel](metalport/infer_paged.metal) skips masked key and value reads and returns zero output and negative infinite log normalizer for an empty row. Separate compiled variants keep mask reads out of unmasked calls. [Guard tests](tests/test_paged_mask.py) · [M5 measurements](PERFORMANCE.md#masked-prefill-from-page-tables).

### One-dimensional CUDA output allocation

The [binding parser](metalport/cuda_binding.py) accepts a single `numel()` count and an output allocation in either order before a checked one-dimensional launch. The count can use `int` or `auto`, optionally const. Both expressions must reference the first tensor argument. The output can use `torch::empty_like` or `torch::zeros_like`. The translated kernel writes every live output without reading it first, so the allocator can omit the separate zero fill. This proof excludes scatter, accumulation and partial output writes.

Inline callers may supply the literal CUDA runtime header and empty compiler or linker flag entries. The [guard tests](tests/test_generated_binding.py) reject actual link flags, unexpected includes, altered grid bounds and mismatched tensor layouts. The [KernelBench probe](PERFORMANCE.md#kernelbench-addition-and-qwen-residuals) imports the addition example unchanged. The GELU example uses the [paired export path](#paired-cuda-exports).

### Paired CUDA exports

The [binding parser](metalport/cuda_pair.py) recognizes a pair of inline exports around one unary kernel. One takes an output tensor and a const input reference, launches the kernel and returns the same output object. The other calls `torch::empty_like` and delegates to the first. The parser verifies both signatures, the kernel argument order, the count, the block size and the grid calculation. Only recognized headers, validation macros and a checked ceiling division helper are accepted. Unknown host code, arbitrary preprocessing and additional launches remain unsupported.

Both routes require nonempty, contiguous FP32 MPS tensors with matching shapes and independent storage for input and output. A caller can supply a contiguous view with a nonzero offset. MetalPort checks every property even when the upstream guard would accept a match on only one. The generated shader may read through a pointer without a const qualifier only when the binding proves its role and all writes target the output. [Guard tests](tests/test_cuda_pair.py) · [KernelBench and SigLIP measurements](PERFORMANCE.md#kernelbench-gelu-and-siglip).

### Segmented mask packing

`flashinfer.segment_packbits` and `flashinfer.quantization.segment_packbits` accept a flat boolean tensor and a colocated int32 or int64 vector of bit boundaries. Boundaries must start at zero, span the input and never decrease. Empty segments are valid. The [packer](metalport/infer_attention.py) returns uint8 bytes and int32 byte boundaries. It supports up to 65,536 segments and fewer than 2³¹ bits. On MPS, it checks the boundary vector on the host and packs the data in [one Metal dispatch](metalport/segment_pack.metal). CPU inputs use explicit PyTorch operations.

For multiple requests, pass `batch_invariant=True` to the paged prefill constructor and use BF16 queries and cache, an explicit mask, no window and no soft cap. Flatten each query × key matrix in row-major order. Pack with `bitorder="little"` and a boundary before each request. Pass only the packed data as `packed_custom_mask`. Each request starts at a fresh byte. Rows within it have no padding. A buffer alone cannot identify the bit order or validate its contents.

[Tests](tests/test_segment_pack.py) and [measurements](PERFORMANCE.md#segmented-masks-and-bf16-generation) cover isolated versus batched requests on M5. Cross-device bit identity, CUDA fingerprints, cache quantization and general batch invariance remain unverified. The [precision update](#bf16-paged-dot-products) resolved the observed Qwen token divergence. This path requires explicit selection.

### BF16 paged dot products

The [paged shader](metalport/infer_paged.metal) uses compensated summation for BF16 in both prefill and decode. It keeps the rounding error from each FP32 addition during the dot product and SIMD reduction. For uncapped scores it stores the remaining correction separately until subtracting the row maximum. A second reduction centers very large corrected scores before exponentiation. This uses an extra 8 KiB of threadgroup memory per group. FP16 and FP32 use the existing arithmetic.

[Precision tests](tests/test_paged_precision.py) cover cancellation, positive and negative shared offsets, capped scores, both mask formats and mismatched KV types. The [model checks](PERFORMANCE.md#bf16-paged-attention-precision) verify greedy tokens on six prompts. Intermediate values can differ. Inputs that overflow FP32 arithmetic and cross-device reproducibility remain unverified.

### Parallel paged decode

The [planner](metalport/infer_paged.py) splits a decode batch when the longest visible suffix has at least 256 keys and the temporary tensor fits in 16 MiB. Smaller batches by key length and larger temporary storage requirements select the single-pass kernel. Prefill uses the original path. The [current decode path](#long-context-decode) extends that limit for decode only.

Each 128-key interval produces FP32 weighted values, a denominator and two components of the softmax center. The [merge](metalport/infer_paged.metal) uses each request's own visible length, skips unused slots and rescales the partial results before the final output conversion. The extra allocation uses four bytes × requests × query heads × maximum intervals × (head width + 3). The caller's workspace remains untouched. Summation order changes, so output bits can differ.

[Tests](tests/test_split_decode.py) cover thresholds, memory bounds, invalid buffers, a left window starting inside a page and BF16 score offsets. [Measurements](PERFORMANCE.md#parallel-paged-decode) include the long-cache Qwen comparison and an unresolved exploratory repeatability failure.

### Dense grouped-query decode

The following limits describe v0.17. See [short grouped queries](#short-grouped-queries) for the v0.18 extension.

The [SDPA adapter](metalport/sdpa_layout.py) recognizes inference calls with `enable_gqa=True`, a single query position, zero dropout and no causal flag. It accepts contiguous MPS FP16 or BF16 tensors with shapes `[batch, query_heads, 1, width]` and `[batch, kv_heads, length, width]`. Query heads must be a larger integer multiple of KV heads. The supported cache length is 1,024–4,096, with widths up to 256. A shared contiguous boolean mask can have shape `[1, length]`, `[1, 1, length]` or `[1, 1, 1, length]`. An entirely masked row returns zeros.

The [Metal implementation](metalport/infer_paged.metal) treats each dense request as one page. It reads KV groups in place and uses the existing 128-key reduction with a 16 MiB temporary limit. Calls outside the checked subset, including autocast and per-head masks, retain PyTorch behavior. For source placement, pass `external_sdpa=True` when the SDPA call occurs inside a dependency such as Transformers. Dynamic placement covers these calls directly.

[Guard tests](tests/test_dense_gqa.py) · [M5 accuracy and latency](PERFORMANCE.md#dense-grouped-query-decode)

### Checked launch loops

These additions ship in v0.18. The [CUDA parser](metalport/cuda_subset.py) accepts a final one-dimensional grid-stride `while` or `for` loop when the index starts at the global lane, the bound is strict and the increment is exactly the grid width times the block width. That product may be a separate integer local. The body must be element-local, with a single destination. Signed counter overflow, extra index arithmetic, synchronization, early returns and skipped increments remain outside the proof.

The [extension loader](metalport/cuda_binding.py) permits a fixed positive grid only under that coverage proof. The [CuPy planner](metalport/cupy_plan.py) recognizes a module-level source string assigned once. It leaves the actual variable read in place and the runtime checks the source again. This does not authorize arbitrary Python string construction, compiler options or host code.

The [Triton planner](metalport/vector_plan.py) accepts a final masked row loop with zero or one uniform boolean branch. It checks `range` or `tl.range` over offsets or tile IDs. For tile IDs the extent must be `tl.cdiv(width, block)` and the address must add the lane to `tile * block`. Rows can have different input and output pitches. The launch checks shapes, aliasing, mask coverage and signed address bounds. [Examples](validation/round118/callers/tiles118.py) and [mutation tests](tests/test_loop_coverage.py) cover this subset. MetalPort does not load arbitrary Triton IR.

The [strided update planner](metalport/strided_plan.py) also accepts a separate scalar load followed by an in-place add, subtract or multiply over a masked row loop. The [runtime](metalport/vector.py) verifies the actual row and column strides, nonoverlap, shape, dtype and disjoint scalar storage before writing. The [Liger check](validation/round118/liger.py) exercises this path in inference mode.

### Strided key and value caches

The current [dense attention reader](metalport/infer_paged.py) accepts independent, nonnegative batch, head and token strides. This includes a prefix of a preallocated cache, interleaved keys and values, offsets, stepped slices and shared read-only batches. Each feature vector must have unit stride. The complete address span including holes and offsets must fit below 2³¹ elements. Explicit grouped SDPA also accepts unbatched head × token × width inputs. This extension concerns cache reads only.

Queries can share key and value reads across positions or within one KV group. Single-token sharing supports equal widths of 64, 96 or 128 with no mask or a boolean mask shared by heads. Per-head visibility, additive bias and custom modifiers retain independent head reads. The kernel selection depends on shape and precision. [Tests and measurements](validation/round124/README.md) cover storage bounds, masked rows, compiled attention and pretrained models.

### Short grouped queries

In v0.18, [dense grouped attention](metalport/infer_paged.py) accepts one to eight query positions. KV can be packed in head-major order or stored in sequence-major order and transposed to the logical head-major shape. Both caches must share a supported order. The kernel reads the original KV storage and materializes only a short query or mask when necessary. Boolean masks of rank two to four can broadcast over batch, heads and queries. The final extent must match the full cache length. Fully masked queries return zeros. See [long-context decode](#long-context-decode) for the current limits.

For Transformers models which repeat masked KV before calling PyTorch, the optional [backend](metalport/hf_attention.py) registers one attention function and the standard SDPA mask builder under a separate name. This is a process-wide registration. Select it per model during setup. No changes to model source or weights are needed. Tested with Transformers 4.57.3.

```python
from metalport.hf_attention import register

model.eval()
model.set_attn_implementation(register())
# Run inference under torch.inference_mode().
# Restore the stock implementation when desired.
model.set_attn_implementation("sdpa")
```

For ineligible inputs the backend delegates to Transformers SDPA. Training, sliding windows, causal flags and dropout do not select this masked fast path. [Qwen and Llama checks](PERFORMANCE.md#short-grouped-queries) have different scopes.

### Separate checkpoint files

[PipelineStage](metalport/sharding.py) accepts an optional rank-ordered `shard_hashes` list. Pass only the local safetensors file as the first argument and supply the complete disjoint stage keys to every rank. Each process verifies its file and keys. The group checks agreement on the ordered digests and partition before any inference. The caller must establish an authoritative manifest. Without hashes, the previous single-file interface still applies.

[ExpertParallelGroup](metalport/expert_parallel.py) assigns whole bias-free gated SiLU experts to individual ranks. All ranks supply the same mapping from integer IDs to owner rank and file SHA-256. Only the owner supplies the path for an expert. By default, floating and supported block-scaled FP8 weights are expanded to FP32 locally. A rank-zero callback chooses experts during inference. Only the owner and controller exchange activations, with collective status checks for all ranks. Calls are serial. Explicit Gloo initialization and a finite timeout are required. Rebuild after a transport failure and discard any partially updated model state.

See the [Qwen pipeline](validation/round118/pipeline.py), [DeepSeek routing](validation/round118/live.py) and [peer loss](validation/round118/disconnect.py) probes. Local CPU and MPS processes share physical memory. No performance or reliability claim is made for independent accelerators.

## MetalPort v0.18 extensions

### Packed FP8 inference

[BlockFP8Linear](metalport/packed_linear.py) accepts contiguous CPU E4M3FN or E5M2 matrices and positive multiplicative FP32 scales per 128 × 128 block. Width must be a multiple of 128. The last row block may be short. The constructor rejects nonfinite codes and unsafe scales. At inference it expects a two-dimensional FP32 MPS input with autocast disabled. It decodes values in registers and accumulates in FP32. Rounding can differ from a dense GEMM.

For [ExpertBank or load_expert_block](metalport/experts.py), supply the ordinary block-128 specs and explicitly declare the three weight names in gate, up, down order, e.g. `packed_swiglu=("w1.weight", "w3.weight", "w2.weight")`. This replaces the entire expert forward with `down(silu(gate(x)) * up(x))`. Use it only for stateless bias-free experts with exactly these operations and no other state. The meta shapes and checkpoint must agree. Cache accounting includes the scale grids. [ExpertParallelGroup](metalport/expert_parallel.py) exposes the equivalent choice as `packed=True` for MPS workers. The default remains expanded. Gloo still stages interprocess activations on CPU.

### Multi-output translation

The [CUDA translator](metalport/cuda_subset.py) can prove two to four independent, unconditional FP32 stores under one checked one-dimensional bound or stride loop. Outputs must be distinct and separate from inputs. The [launch layer](metalport/cuda_launch.py) passes checked element offsets directly to Metal. [Inline bindings](metalport/cuda_binding.py) can return a vector containing the fresh outputs in a verified permutation. One PyBind11 module can also link mixed single-tensor and vector exports from separate checked CUDA files. The parser accepts explicit C++17 standard flags for this language subset and rejects fast math. [Examples](validation/round119/callers/split119.py) and [invalid forms](tests/test_multi_outputs.py) describe the tested syntax. General aliasing, conditional stores, pointer arithmetic and arbitrary host code remain outside this route.

### Row reductions in Triton

The [row planner](metalport/row_program.py) accepts two to four pointer and pitch pairs, a width and a constexpr power-of-two block up to 65,536. It checks the row ID, lane expression, own-pitch addressing, column bounds and coverage. Values can carry across bounded tile loops. Supported operations include reductions, comparisons, selection, elementary functions, indexed reads and one ordered scalar correction after a tile store. A barrier here only orders a single program's writes to its row. Cache hints do not control Metal cache placement.

Use finite FP32 inference rows, with a one-dimensional grid of one program per row. [Runtime checks](metalport/row_runtime.py) bound the number of elements and tiles and reject overlapping outputs. The [Metal generator](metalport/row_codegen.py) compiles one threadgroup per row. Indirect column accesses are checked before committing output. The CPU path interprets the same instructions. The tested Liger backward kernels are explicit gradient calculations. General autograd, arbitrary TTIR, autotuning and synchronization across programs remain unverified.

### Long-context decode

Dense grouped SDPA accepts 1–8 query positions and 1,024–32,768 keys with FP16 or BF16 activations. A broadcastable rank 2–4 mask with the full key extent may be boolean, FP32 or the activation dtype. Additive negative infinity excludes keys. A fully excluded row returns zeros. [Other eligibility checks](metalport/sdpa_layout.py) still apply. The selected route avoids the [observed mixed-mask crash](PERFORMANCE.md#long-context-attention) only for eligible inputs.

[Paged decode](metalport/infer_paged.py) supports up to 32,768 visible keys including a short suffix of a longer logical request. Paged prefill retains the 4,096-key bound. Both long decode paths split keys into at most 256 intervals. Larger batches reuse up to 16 MiB of FP32 partials across query and head groups. This limit excludes masks, the KV cache, the result and other model memory. The grouped dense changes do not alter default ungrouped attention.

## MetalPort v0.19 extensions

### Sharded model execution

[staged_gloo](metalport/collectives.py) temporarily replaces selected synchronous `torch.distributed` operations including `all_reduce`, `all_gather`, `reduce`, `gather` and `scatter` inside a dedicated inference worker. Use one serial caller per process and the same sequence on all ranks. Initialize the default Gloo group first with a finite timeout. Direct aliases imported before entering the scope bypass the bridge. Do not retain aliases after exit.

```python
from metalport.collectives import rank_reader, staged_gloo

# model already has the local shapes and the upstream parallel layout.
read = rank_reader(model, state.__getitem__, rank, world_size)
model.load_state_dict({key: read(key) for key in model.state_dict()})
with torch.inference_mode(), staged_gloo():
    logits = model(tokens)
```

The reader accepts unchanged CPU fields or an even split along a single dimension implied by the template. The caller must know that this split is valid for the checkpoint. Packed QKV, tied fields, permutations and optimizer state require separate verification. The reader alone does not partition a model. [ExpertBank](metalport/experts.py) and `load_expert_block` accept `local_indices`, an increasing tuple naming exactly the populated slots of a sharded ModuleList. The checkpoint reader receives global indices. An absent slot is rejected before cache mutation. The default still requires every slot.

The collective bridge stages contiguous, nonempty CPU or MPS FP16, BF16 or FP32 tensors on CPU. Rooted reduce, gather and scatter require a consistent root and separate output storage where applicable. See the [validation panel](benchmarks/field/CONTINUITY.md). Order, shape and dtype are checked across participants. No async work handles or subgroups are supported. All ranks must enter the scope. After transport failure discard the group, scope and any partially updated model state. [Validation](validation/round120/README.md) used one M5 and loopback only.

### CUDA scalar device functions

The [device helper parser](metalport/cuda_helpers.py) accepts up to eight preceding `__device__` definitions, with optional inline or force-inline qualification. Each returns one expression over one to four FP32 scalars. Calls can use previously defined helpers. The parser rejects recursion, pointers, external state and unsupported syntax, even in unused helpers. Expression expansion is bounded. The checked numeric operations now include `fmaf`, `fminf`, `fmaxf` and `rsqrtf`. The finite-input comparisons do not establish platform-wide floating-point equivalence.

[CuPy and PyTorch examples](validation/round120/callers/affine120.py) use the same kernel. PyTorch inline builds still produce a static review finding before runtime verification. No arbitrary build script or CUDA compiler is invoked by MetalPort. NVRTC is a separate offline validation tool.

### Mixed precision row reductions

The [row planner](metalport/row_program.py) tracks each input pointer separately. FP16 and BF16 inputs require an explicit `.to(tl.float32)` immediately on every load of that pointer. FP32 arithmetic and reductions precede conversion at the store. This applies to the checked row subset, including `tl.rsqrt`. Inputs and output can have different floating-point storage types. [The residual RMS example](validation/round120/callers/norm120.py) exercises independent pitches, tiled accumulation and tail masks.

### Independent key and value layouts

[Dense short-query attention](metalport/infer_paged.py) accepts independent head-major and sequence-major K and V storage. Q and K widths must match. The value width can independently range from 1 to 256 and determines the result width. Ordinary equal-head SDPA can select the path for unequal value widths or additive FP32 masks. Grouped inputs still require explicit GQA. Existing dtype, length and inference guards remain in force. Paged KV still requires equal shapes.

The [shared-read kernel](metalport/query_tile.metal) groups two to four queries with key width 64, 128, 192 or 256 and value width 128. It uses no mask or a boolean mask. Two masked queries retain the separate path. The same 16 MiB partial-buffer budget applies to both. Additive masks use the separate path.


## Optional compatibility controls

* For [mixed lengths](benchmarks/field/MIXED_REPLAY.md#try-mixed-lengths), use `capture_decoder(model, capacity, max_batch=4, mixed_lengths=True)` in FP32 or BF16. Each row has its own cache. Prefill accepts one contiguous live span per row. Pause, reorder, fork or replace rows without rebuilding unaffected histories. Rows run serially.
* [Dynamic graphs](benchmarks/field/MIXED_REPLAY.md#state-across-graph-calls) accept `mutable_buffers=("cache.slots",)` for named in-place state. Use `with metalport.graph.replay_transaction():` to roll back synchronous replays together. Keep exclusive access.
* [Native queue handoff](benchmarks/field/MIXED_REPLAY.md#native-queue-handoff) on the verified 2.14 build supports `graph.replay_async(stream, wait_for=(ready,))` for pure fixed ATen graphs without random draws or host checks. Consumers must wait for the returned event and protect buffers through the last read.

* Use [`metalport.graph.capture_decoder(model, capacity)`](benchmarks/field/CAUSAL_REPLAY.md#try-it) for a supported full-attention Transformers decoder on MPS. [BF16 decoding](benchmarks/field/BF16_REPLAY.md#try-it) accepts `max_batch=3` for up to three equal-length, unpadded sequences. FP32 and the default BF16 setting handle one. Inside `torch.inference_mode()` with MPS autocast off, call `prefill(ids)` then `step(token)`. Each returns next-token logits for the whole batch. The plan owns the cache and calibrates matrix shapes. It can rebuild the prefix at a reduction boundary, so it can cost more than ordinary KV decoding. Reuse it across prompts.
* Use [`fuse_attention="sdpa"`](benchmarks/field/ATOMIC_REPLAY.md#choosing-an-attention-mode) in `capture_dynamic` to fuse explicit attention calls while keeping decomposed attention arithmetic intact. Nested graphs now receive the same lowering and bounds checks on the executed path.
* Use [`compile_attention(score_mod, erf_mode="torch_arm")`](benchmarks/field/ATOMIC_REPLAY.md#gaussian-peak-gradients) to match ARM PyTorch FP32 rounding near saturated Gaussian scores. Keep the default `"precise"` for the higher-precision reference.
* The [atomic operations report](benchmarks/field/ATOMIC_REPLAY.md#cuda-ptx-and-triton-atomics) lists the supported 64-bit operations, masked Triton exports, and limits on ordered execution.

Use the [M5 validation report](benchmarks/field/CONTINUITY.md) to check the exact models, versions, numerical limits and failure cases.

* **Dynamic replay.** Pass `fuse_attention="auto"` to `metalport.graph.capture_dynamic` to fuse eligible score operations and retain native scaled dot product attention. Call `graph.manual_seed(seed)` to isolate replay draws. The MPS generator must be exclusive during these operations. For cache buffers, the optional `state_mode="journal"` restores supported writes in reverse order on a handled replay failure. The caller must own all affected buffers exclusively.
* **Gradient agreement.** Call the function returned by `metalport.compiler.attention.compile_attention` with `score_backend="native"` to run the compiled score modifier with FP32 score matrices, MPS softmax and MPS value projection. Smooth modifiers use the native MPS query-key product. For supported hard score boundaries and trigonometric maxima, MetalPort compensates the dot product and rounds after scaling and adding the mask. Use `score_backend="compensated"` to compensate every dot. This can cost extra time and can still disagree with CPU FP32 or native MPS at near ties. It supports equal and grouped query heads and at most 16,777,216 scores. One FP32 score matrix can consume 64 MiB, plus temporary tensors, saved activations and gradients. The default keeps the streaming reduction.
* **State-space models.** The importer recognizes `causal_conv1d_fn`, `causal_conv1d_update` and `causal_conv1d_varlen_states` on the tested import paths. Packed state returns require a single concatenated stream, distinct nonnegative int32 sequence IDs and matching strictly increasing int32 offsets on the same device. Initial packed states and empty sequences are unsupported. Packed scans use one Metal launch for all sequences and validate offsets and segment labels on the host. Circular convolution updates allow distinct cache rows and reject ambiguous duplicate writes. These are PyTorch and Metal adapters for the Python API.
* **Distributed numerical checks.** Inside `torch.inference_mode()` and `metalport.collectives.staged_gloo()`, enter `metalport.ordered_rows.ordered_row_projections(model, RowParallelLinear, balanced=True)` on every rank. The selected class must perform a bias-free linear operation on equal FP32 feature shards followed by a sum. Keep parameters fixed. This diagnostic stores each full projection on one rank, gathers input parts, then broadcasts its output. With `balanced=False`, every rank caches all selected projections. The per-rank `max_bytes` limit covers the extra cached weights and separately the joined input. Communication buffers and the original model require additional memory.
* **Indexed updates.** Journaled replay handles supported `index_add_` and `scatter_add_` writes into caller-owned buffers. Repeated destinations accumulate contributions. Restoration covers affected storage even if another write aliases it. Floating-point addition order can still affect rounding.
* **ONNX interchange.** `metalport.onnx_graph.ONNXGraph(path)` accepts trusted opset 17 and 18 graphs with one input and one output. Tested inputs include FP32 images, FP32 Mel features and bounded rank-two int64 token IDs. Host checks handle index metadata. Floating-point activations stay on MPS. External data and unknown operators are rejected. TensorRT engines still require a separate runtime.
