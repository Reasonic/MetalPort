# What the RTX 4070 verified

[Compatibility plan](../../../COMPATIBILITY_PLAN.md) · [Saved results](../../../evidence/field/rtx) · [Offline verifier](verify.py)

**14 more checks completed, bringing the plan to 47/51.** A physical M5 and RTX 4070 Laptop GPU ran the two-rank sharding and recovery test. The M5 alone was faster on this tiny decoder. The 4070 also supplied real CUDA outputs for the compiler, graph, CuPy and TensorRT checks.

The Mac used PyTorch 2.9.1 and an opt-in 2.14.0 build for native queues, with implicit MPS fallback disabled. The Windows 11 laptop ran Ubuntu 24.04 in WSL2, one 8 GB RTX 4070 Laptop GPU (SM89), PyTorch 2.9.1+cu128, CuPy 13.6.0 and Triton 3.5.1. The Windows driver changed from 576.83 to 610.74 during the study. After the change the WSL loader crashed even for device enumeration. Selecting the matching Windows-supplied Linux driver libraries for individual test processes restored CUDA access. The second run used that path. The driver and loader changed together, so this isolates a software difference without attributing it to a specific driver change.

## Graph lifetime

**U11.7** compares the [same three-queue recording](../GRAPH_LIFETIME.md) with CUDA. All 48 state and destination hashes matched, including the overlapping slice, alternate Boolean inputs, stable addresses and resets after replays 24 and 48. [Two traces](../../../evidence/field/rtx/timeline.json) on the original driver and [another on 610.74](../../../evidence/field/rtx/timeline-610.json) recorded five CUDA events per replay in dependency order. Event offsets include instrumentation and are unsuitable as performance measurements.

- CUDA retained 512 bytes after reset and 1,024 bytes after recapture and reset. Views from both captures remained readable. The allocator reserved a 2 MiB segment until views and owners were released and the cache was emptied.
- [Without an owning graph](../../../evidence/field/rtx/negative.json), the first 24 replays succeeded and the second capture hit a PyTorch allocator assertion. Keeping an owner alive for the shared pool allowed both captures to finish.
- [A separate MPS probe](../../../evidence/field/rtx/mps.json) reused a 128-byte staging buffer twice across two graphs. The final reset released the pool while the earlier output stayed unchanged. The two probes use different allocation mechanisms. General CUDA allocator capture and arbitrary device commands remain open.

## Compiler and callers

| Check | Paired result |
| --- | --- |
| U01.2 · Divergence | 28/28 nested-loop cases per build. Branches rejoin before a shared-memory exchange with a launch mask of 1–32 live lanes. Metal rejects two invalid barriers without publishing writes. |
| U01.3 · Block atomics | 260 signed and 260 unsigned 32-bit contests per device and build. One winner reads the initial value and every other lane observes the winner. The winner can vary. |
| U01.5 · Device functions | 548 FP32 inputs per function. Absolute values match except NaN payloads. Exponential results differ by at most two FP32 representable steps outside NaNs. The unchanged TritonBench sine caller matched all finite CUDA results over 13,204 inputs. |
| U02.5 · Inline PTX | All 65,536 selector patterns for Triton `prmt.b32` matched CUDA and a CPU byte selector exactly. The shared lowering checks operand widths and implements sign replication. |
| U03 · torchsort | 96/96 comparisons per build against the original CUDA extension and CPU control. Includes tied inputs, rank, sort and isotonic forward/backward calls. Maximum absolute MPS–CUDA difference 0.000145 with the existing combined absolute and relative tolerance of 1e-5. |
| U07 · TritonBench FlashAttention | 12/12 causal and noncausal FP16 comparisons per build against Triton on CUDA and CPU FP64 attention. Maximum absolute MPS–CUDA difference 0.000977 with 0.002 absolute and relative tolerances. |

[CUDA source probes](kernels.py) initially failed on dynamic warp masks, block CAS, standalone std math and inline byte permutation. The fixes restrict barriers to one full set of launched lanes in one block. CAS uses a relaxed device-scoped operation that also covers the block. Exponential underflow uses a shifted argument and constructs the subnormal bits before storing. NaNs are checked by classification. [Real callers](callers.py) use the pinned [torchsort source](../../../evidence/field/rtx/torchsort.json) and [TritonBench revisions](../gaps/lock.json). Attention uses the opt-in tensor tile path. General async pipelines, external SDK linking, arbitrary builds and arbitrary fused kernels remain open.

## CuPy and binary execution

**U04.5 and U17.5** include borrowed streams, live ownership, device pointer attributes and failed launches. Native CuPy exposed CUDA device memory on device 0. MetalPort uses handles tied to MPS tensors and queues. It rejected foreign integer handles. CUDA returned 500 for an absent symbol and 1 for an oversized block. MetalPort raised Unsupported. The invalid requests left the output unchanged.

The [corpus](corpus.py) uses 400 distinct kernels, 806 valid calls per layout, seed 18200000 and [hash-locked compiler inputs](../ARCHITECTURES.md). Each NVIDIA allocation had a 256-byte guard on each side. Pointer results were normalized to element offsets. Integers and unchanged buffers require equality. FP32 outputs use the existing absolute and relative tolerance of 3e-5. The exported calls use complete buffers. The truncated Metal safety probes must never be launched on CUDA.

| Windows driver | PTX targets run through the driver JIT | Cubin and machine-only fatbin targets | Calls passing against the M5 SM89 reference and CPU |
| --- | --- | --- | ---: |
| 576.83 | 70, 72, 75, 80, 86, 87, 89 | 80, 86, 89 | 10,478/10,478 launched |
| 610.74 | Same seven | 80, 86, 87, 89 | 12,090/12,090 launched |

The earlier driver refused all 800 SM87 machine-code images at load time with status 209. Those refusals are separate from the launch count. The 13 shared reports reproduced byte for byte on the newer setup. All 32,310 guarded allocations passed on 610.74. These are different builds of the same kernels on one SM89 GPU. Machine code for SM70, 72, 75, 90, 100, 101 and 120 has no matching NVIDIA execution result here.

**Matched-image rerun on 610.74.** MetalPort loaded the very same images used by the CUDA driver for each combination. [The direct comparisons](../../../evidence/field/rtx/paired.json.gz) passed **12,090/12,090**. All compared arrays were numerically equal on 11,459 calls. The remaining 631 were within tolerance. The maximum absolute difference was 1.91e-6 for machine code and 9.54e-7 for PTX. Each compressed row records the kernel key, equality with the earlier M5 SM89 baseline and maximum absolute difference against the matching CUDA run. Equality is counted from the last field. It includes signed zeros.

A separate [20-image panel](images.py) passed all 124 checks exactly. A deliberate [trap](fault.ptx) was run in disposable processes as PTX, cubin and machine-only fatbin. All three wrote 42 on the valid branch. CUDA reported status 719 on the trap and CuPy warned during module teardown. MetalPort now translates the SM89 BPT.TRAP encoding, raises Unsupported and preserves the prior value. A fresh process repeated the 124 checks on each host. The CUDA context failure and Metal rollback have different semantics. Broader machine instructions, module linking, other toolkits and general driver behavior remain outside this comparison.

**U04.1 stays open.** The [most recent revisions checked](../../../evidence/field/rtx/upstream.json) matched the pinned source. [NVRTC on SM89](../../../evidence/field/rtx/nvidia.json) reported three undefined async operations and three invalid assignments in case 5. Case 104 compiled but its invalid negative read was excluded from CUDA execution. The [unedited build score](../../cupy/RESTORED.md) remains 199/200. A corrected revision or authoritative solver specification is still needed.

A follow-up checked the latest commit for each file and the [eight related solver files](https://github.com/aladinibz/AladinEquationVinfinity/tree/09fa820d677b098821d27dc325318592b2350ecd/Sims). The MEP file is byte-identical to case 5. SOTA01 reads a packed vector and writes separate components. V6 uses separate arrays. None specifies how to write the fourth component or handle the original halo. The [overlap routine](https://github.com/NVIDIA-TAO/tao-deploy/blob/afaddd09e8182c9f6964da12a60976a855d6fb0e/nvidia_tao_deploy/cv/pointpillars/utils/rotate_iou_pycuda.py) is also unchanged. The [review record](../../../evidence/field/rtx/solver-review.json) records the tree revisions and solver digests. This was a source review only.

## TensorRT

**U12.2–4** used TensorRT 10.9.0.34 on the 4070. The [static engine](../../../evidence/field/rtx/static.json) accepted four rows and rejected 1 and 9. The [dynamic engine](../../../evidence/field/rtx/dynamic.json) and [plugin engine](../../../evidence/field/rtx/plugin.json) accepted 1, 4 and 9 rows and rejected 0 and 10. Each report retains the plan hash, binding metadata, inspector layers, output bytes and runtime versions.

**Direct plan execution remains blocked.** The inspector shows a fused projection with a features input and no recoverable weight tensor in that layer description. The Metal path checked the hashes, then used the original ONNX graph and explicit plugin source. Both M5 builds matched all seven output tensors byte for byte. [LinearPlugin](../../../metalport/trt_source.py) accepts an explicitly reviewed source entry with a matching namespace, name, version, digest and scratch convention. The two FP32 stages used 8, 32 and 72 bytes of scratch. The tests reject mismatched identities and invalid workspace shapes. The example plugin is a controlled fixture. No opaque plan or closed plugin runs on Metal.

## Physical sharding

**U16.2–5** ran the [two-head decoder](shards.py) with one rank per physical GPU. Each rank loaded 5,760 bytes of weights, with 1,664 shared bytes for embeddings and routing and 4,096 distinct bytes for its attention head, output projection and expert. Both ranks ran four prompt steps and five cached steps in fixed, greedy and routed modes. Each run checked 18 score vectors and 18 prefix cache hashes against an independent full-prefix CPU FP64 calculation. Maximum absolute score error was 3.63e-8 or less. All token choices, owner IDs and FP32 cache hashes matched.

Each of [two runs](../../../evidence/field/rtx/shards.json) terminated a remote worker during load, exchange and cached decoding. The six exits were detected in 0.24–2.98 seconds. Stale links were refused, and fresh processes repeated all three modes. This exercises worker loss over SSH. A cable pull and machine power failure were outside the test.

| Same routed decoder | First token, ms | Decode, tokens/s | Total, ms | Waiting on peer, ms |
| --- | ---: | ---: | ---: | ---: |
| M5 alone | 7.75 | 487.9 | 17.99 | 0 |
| M5 and 4070 | 50.79 | 78.4 | 114.37 | 73.36 |
| M5 alone, repeat | 8.16 | 525.1 | 17.69 | 0 |
| M5 and 4070, [repeat](../../../evidence/field/rtx/shards-repeat.json) | 48.65 | 81.7 | 109.78 | 69.28 |

Medians of five warmed runs exclude process and checkpoint setup. Both configurations perform validation transfers. Wait time includes remote work and host staging. Sampled MPS tensor allocation fell from 20,736 to 12,800 bytes. The CUDA allocator peak was 8,534,016 bytes including runtime work buffers. These counters use different methods. The small model verifies partitioning and recovery. It cannot predict speed or usable capacity for a large pretrained checkpoint.

**U15 control.** [The ordered exchange](exchange.py) performed 40 rounds of broadcast, sum, gather, reduce-scatter and send/receive, with explicit GPU synchronization and both ranks acknowledging results before buffer reuse. Five mismatched descriptors were rejected. It stages FP32 through CPU and SSH. NCCL 2.27.5 passed four single-rank operations. U15 still requires two Apple GPUs for the Apple run and two CUDA GPUs for the NCCL run, followed by the failure comparison.

## Reproduction

Both builds passed 273 regression tests each with Transformers 4.57.3, plus 14 graph tests on the native-queue build. The [new tests](../../../tests/test_rtx_reference.py) cover the transport, binding identity, unsafe masks, type guards, underflow and byte permutation. The [binary tests](../../../tests/test_binary.py) check trap encodings and altered instructions.

From the repository root, audit the saved summaries and check the original ordered replay hashes offline.

```sh
python3 benchmarks/field/rtx/verify.py
python3 -m benchmarks.field.verify_graph_lifetime
```

For fresh runs use a separate writable checkout on each machine. Run Python with assertions enabled. Install the compiler dependencies on macOS and the CUDA packages above on Linux. Keep compiled libraries and TensorRT plans local. These commands assume the same relative paths on each machine.

```sh
export PYTHONPATH=.
export PYTORCH_ENABLE_MPS_FALLBACK=0
b=benchmarks/field/rtx
d=.cache/rtx
mkdir -p "$d"
```

### Graphs, compiler and real callers

Follow [ordered replay](../GRAPH_LIFETIME.md) for the baseline. On Linux run these probes in separate processes. The unanchored probe is specific to the tested PyTorch version.

```sh
python "$b/lifetimes.py" cuda "$d/timeline.json"
python "$b/lifetimes.py" cuda "$d/second.json"
python "$b/lifetimes.py" cuda "$d/negative.json" --unanchored
python "$b/kernels.py" cuda "$d"
python "$b/engines.py" "$d" static dynamic plugin
```

Transfer the exported permute.json, the three locally built .plan files and their JSON reports to the Mac under the same scratch path. Only hashes and inspector data are read from the plan bundle on Mac. Use the native-queue build for the lifetime probe. The engine comparison also needs ONNX.

```sh
python "$b/lifetimes.py" mps "$d/mps.json"
python "$b/kernels.py" mps "$d"
python "$b/engine_mps.py" "$d"
```

For the external callers, use the [pinned sources](../gaps/lock.json) under .cache/macgap and the [original torchsort revision](../../../evidence/field/rtx/torchsort.json) in an isolated directory named by SORT. On Mac prepare the CPU installation as in [the original panel](../LOCAL30.md) and configure the [offline Triton exporter](../offline_triton.py). On Linux use a scratch copy of the upstream tree and run the build below. It writes two extension modules there.

```sh
python "$b/build_sort.py" "$SORT" evidence/field/rtx/torchsort.json
```

Run the next block with DEVICE=cuda first, then copy sort.npz, attn.npz and sine.npz from the Linux scratch directory to the Mac scratch directory and repeat with DEVICE=mps.

```sh
python "$b/callers.py" sort "$DEVICE" "$SORT" "$d"
python "$b/callers.py" attn "$DEVICE" .cache/macgap "$d"
python "$b/sine.py" "$DEVICE" "$d"
```

### Binaries and CuPy

Prepare the [locked architecture panels](../ARCHITECTURES.md) in .cache/partial8/smNN. The Mac exports inputs, CPU outputs, SM89 outputs and per-image hashes. Transfer the generated field and legacy directories under the same scratch path to a trusted CUDA host. Only execute reviewed, locally generated fixtures. Never run arbitrary received GPU images.

```sh
python "$b/corpus.py" prepare
python "$b/corpus.py" legacy
```

Run the grid below with BACKEND=cuda on Linux. The worker writes field JSON reports and delta NPZ files in the working directory. Copy these to the Mac scratch directory and repeat the grid on Mac with BACKEND=metal. The delta archives store CUDA arrays that differed numerically from the original M5 SM89 result. The Metal worker restores them before comparing each corresponding layout.

```sh
for a in 89 87 86 80 75 72 70
do
  python "$b/corpus.py" "$BACKEND" "$a" ptx
  if [ "$a" -ge 80 ]
  then
    python "$b/corpus.py" "$BACKEND" "$a" cubin
    python "$b/corpus.py" "$BACKEND" "$a" native.fatbin
  fi
done
```

For the historical 576.83 control append `--expect-rejection` only to the two SM87 machine-code commands. This requires status 209 for each image. Keep these reports separate. [bundle.py](bundle.py) packs a complete two-driver archive from the scratch directory and checks the input and delta hashes. The offline audit uses the archived run hashes. A fresh run can have different hashes.

Build [the supplementary images](../bitops/build.sh) under CUDA 12.6. Assemble linked.ptx and fault.ptx with `ptxas -arch=sm_89` and package fault.cubin with `fatbinary --create=fault.fatbin --image=profile=sm_89,file=fault.cubin`. Place the images under .cache/rtx/img on both machines. Run `python "$b/images.py" "$DEVICE" images "$d/$DEVICE-images.json"` and repeat with the interop case. The fault, fault.cubin and fault.fatbin cases deliberately invalidate the CUDA process. Use a dedicated idle GPU and separate disposable processes for these probes.

Generate cases.json using the [pinned CuPy loader](../../cupy/run.py) and run the compile-only diagnostics and single-rank NCCL controls on Linux.

```sh
python -c 'import json; from benchmarks.cupy.run import cases,source; c=cases(); print(json.dumps([[i,c[i]["name"],False,source(c[i], True)] for i in (5,104)]))' > "$d/cases.json"
python "$b/nvidia.py" "$d/nvidia.json"
```

### Two physical ranks

Generate the control in a separate process. Transfer **only rank1.npz** to the peer's matching scratch directory. The peer needs PyTorch, NumPy, the peer helper and benchmark scripts. Use a trusted SSH host alias with verified host keys and a peer checkout at ~/metalport. Adapt the Python executable to the peer environment.

```sh
python "$b/shards.py" prepare
python "$b/shards.py" controller "$d/shards.json" ssh -o BatchMode=yes gpu-peer \
  'cd ~/metalport && PYTHONPATH=. exec python benchmarks/field/rtx/shards.py peer cuda'
python "$b/exchange.py" controller "$d/exchange.json" ssh -o BatchMode=yes gpu-peer \
  'cd ~/metalport && PYTHONPATH=. exec python benchmarks/field/rtx/exchange.py peer cuda'
```

For U15.3 use a physically separate Apple host and change the exchange peer argument to mps. No shard files are required for the exchange test. The launcher must supply an authenticated, ordered byte stream. Keep stdout dedicated to the protocol.
