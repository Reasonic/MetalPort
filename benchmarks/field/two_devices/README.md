# What one M5 and one RTX 4070 can check together

[Checklist](../../../CHECKLIST.md) · [M2 and 4070 results and instructions](M2.md) · [Results](../../../evidence/field/two_devices) · [Hardware setup](../rtx/README.md) · [Offline checks](verify.py)

The same M5 ran PyTorch 2.9.1 and 2.14.0 with implicit MPS fallback disabled. We used one RTX 4070 Laptop GPU with PyTorch 2.9.1+cu128 in WSL2. Counts below are per Mac build. This measures correctness. It does not measure throughput.

| Workload | Result | Largest absolute M5 to RTX difference |
| --- | ---: | ---: |
| TritonBench FlashAttention, FP16 | 8/8 | 0.00006104 |
| TritonBench recurrent attention, FP32 | 16/16 | 0.00000716 |
| Rectangular attention with checked boundaries, FP32 | 36/36 | 0.000000060 |
| Streaming FP32 attention across multiple key tiles | 24/24 | 0.000000060 |
| Two explicitly edited CuPy kernels | 26/26 | 0.000000239 |
| TensorRT CUDA graph vs ONNX source replay | 57/57 | Exact bytes |
| Two physical ranks, host staging | 54 successful calls and 7 expected failures | Exact results |

## Attention and Triton

[The runner](tiles.py) extracts two unchanged device functions from [pinned TritonBench files](../gaps/lock.json). It also exercises two [test kernels](edge_kernel.py) with uneven query and key lengths, causal masks, padded rows and a trailing guard row. The streaming cases span 65 to 513 keys. Each block updates the running maximum, denominator and FP32 accumulator, including when the causal mask hides an entire later block. The Mac lowers rectangular blocks to MPS tensor operations. This does not establish general Triton support or fusion into a single Metal shader.

- Compare both outputs and log-sum-exp or recurrent state to CPU calculations with FP64 intermediates. Check all input tensors and untouched storage exactly. Absolute tolerances are 0.002 for FlashAttention, 0.0001 for recurrence and 0.00002 for both rectangular kernels, with 0.00002 relative tolerance.
- At head size 128 the deeper CUDA schedules exceeded the laptop's shared-memory limit. Both devices use two stages for FlashAttention and eight warps with one stage for recurrent attention at that size.
- `boundary_check` clips only the named axes. A partial load requires explicit zero or NaN padding. Fully masked stores are allowed. Unchecked partial blocks, out-of-allocation access, overlapping rows and cross-program write conflicts reject before any store is published.

## Verification scope

The follow-up used the same physical M5 and RTX 4070 Laptop GPU. Each Mac build reproduced all 54 live rank calls and seven failure paths. We also ran [eight new native Triton specializations](../compiler_pair/README.md) on both machines. These share inputs with the existing 184 cases.

We replayed the 184 compiler cases, 84 attention cases, 26 edited CuPy cases and 57 source graph outputs on each Mac build against saved CUDA references. For the [1,000-kernel panel and 168 holdouts](../thousand/README.md), we reran the evidence verifier and rounding analysis only. The separate signed run still has two FP64 exceptions on both GPUs.

On PyTorch 2.9.1 the full suite passed 1,396 tests and skipped 18. The targeted 2.14.0 run with the optional solver passed 215 tests, including all 18 previously skipped. Its single skip required Transformers 4.57 and passed in the full run. We matched test names across logs. These are overlapping runs on one Mac.

## CuPy

[The cross-device experiment](repairs.py) runs the [two earlier source edits](../../cupy/recovery.py) under separate hashes. Eight solver probes vary the density, heat flux and sign of the fourth moment. Eighteen overlap checks include rotated squares, disjoint boxes, four output conventions and a 65-query tail. Both GPU paths check CPU expectations with absolute and relative tolerance 0.00003. Integer sampling with power-of-two scaling keeps the solver inputs identical across processor architectures. The Mac checks each CUDA input digest before launch.

The [original 199/200 score](../../cupy/RESTORED.md) stands. We rechecked both [upstream file revisions](../../../evidence/field/rtx/upstream.json). Neither changed. The original solver fails NVIDIA compilation and the original sort reads a negative index. Neither was launched. Agreement on the edited program cannot tell us which stencil or update order its author intended.

## TensorRT and graph replay

[SourceEngine](../../../metalport/trt_source.py) accepts one trusted build report and its SHA-256-matched ONNX file. It checks named FP32 bindings and fixed or leading-batch profiles. An optional final two-stage plugin requires a caller-supplied source allowlist. It publishes scratch data only after both stages write complete outputs. The original plan is used only by TensorRT on NVIDIA.

[The comparison](profile_replay.py) changes inputs three times per binding. The static case has batch 4. Dynamic and plugin cases each run every batch size from 1 through 9. CUDA graph replay must match eager TensorRT. MPS uses one ATen capture per shape and runs the reviewed plugin separately. Outputs must match eager MPS and CUDA byte for byte. The offline verifier also recomputes the projection, activation and plugin using NumPy. These small fixtures use binary fractions. Arbitrary graph capture and opaque TensorRT plan import remain open.

## Two ranks

[Pair and Responder](../../../metalport/staged_pair.py) exchange FP32 data through a trusted process with binary standard streams. Each side supplies its own input and operation. Both compute and check results. This synchronous transport copies data through host memory and supports up to 12,000 elements per rank. It does not offer NCCL, GPU-direct transfers or distributed atomic commit.

[The runner](ranks.py) checks broadcast from either root, sum all-reduce, all-gather, sum reduce-scatter and exchange. Each isolated failure follows two successful calls. Tests vary the operation, root, shape, timeout, peer exit, missing acknowledgement and result digest. Rank zero checks its original input, discards the channel and reaps the launcher. A fresh channel then completes 40 calls, including immediate input reuse. This gives 14 + 40 successes per run.

The `pair` files cover M5 and RTX 4070. The `loopback` files repeat the test on two processes on the **same M5**. The M2 can serve as a second physical Apple rank once both Macs are free. Comparing NCCL behavior requires two CUDA GPUs.

## Regression coverage

The targeted suite passed 309 tests on each build plus 14 native graph tests on PyTorch 2.14.0. That includes [eight boundary tests](../../../tests/test_two_devices.py) for writes, layouts, precision, process transport and binding lifetime. A local wheel installation repeated those eight tests and reproduced the saved attention, edited CuPy and source replay reports byte for byte on both builds.

## Reproduce

Run from the repository root. The saved-data checks require NumPy and no GPU.

```sh
python benchmarks/field/two_devices/verify.py
python benchmarks/field/thousand/rounding.py
```

For fresh results use separate scratch checkouts with the [previous environment and fixtures](../rtx/README.md#reproduction). On each host prepare the pinned files and inspect them before execution.

```sh
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0
b=benchmarks/field/two_devices
d=.cache/rtx/follow
mkdir -p "$d"
python -c 'from benchmarks.field.gaps import source; [source(n,fetch=True) for n in ("flash_attn.py","attention_fwd_triton1.py")]'
python -c 'import json; from benchmarks.cupy.run import cases,source; c=cases(); print(json.dumps([[i,c[i]["name"],False,source(c[i],True)] for i in (5,104)]))' > .cache/rtx/cases.json
```

On NVIDIA use locally built trusted TensorRT plans. The runner checks their hashes against the reports. A fresh build may produce different plan hashes. Put its three matching JSON reports in the scratch checkout under `evidence/field/rtx` on both hosts.

```sh
python benchmarks/field/rtx/engines.py "$d" static dynamic plugin
cp "$d"/{static,dynamic,plugin}.json evidence/field/rtx/
python "$b/tiles.py" cuda "$d/tiles-cuda.json"
python "$b/repairs.py" cuda "$d/repairs-cuda.json"
python "$b/profile_replay.py" cuda "$d/profile-cuda.json" "$d"
```

Copy `controls.npz` and `repairs.npz` to the Mac's matching scratch directory. Copy the three `*-cuda.json` files to `evidence/field/two_devices`. On the Mac, run once per environment. Set `PEER` to the trusted SSH host and adjust the remote checkout and Python environment.

```sh
v=$(python -c 'import torch; print(torch.__version__)')
e=evidence/field/two_devices
python "$b/tiles.py" mps "$e/tiles-$v.json"
python "$b/repairs.py" mps "$e/repairs-$v.json"
python "$b/profile_replay.py" mps "$e/profile-$v.json"
python "$b/ranks.py" "$e/pair-$v.json" cuda ssh "$PEER" 'cd MetalPort && PYTHONPATH=. python -u benchmarks/field/two_devices/ranks.py peer'
python "$b/ranks.py" "$e/loopback-$v.json" mps python -u "$b/ranks.py" peer
```

For a physical second Mac, set `SECOND_MAC` to its trusted SSH host and use a distinct output file. Keep both machines' chip names and software versions with the result.

```sh
python "$b/ranks.py" "$d/second-mac-$v.json" mps ssh "$SECOND_MAC" 'cd MetalPort && PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 python -u benchmarks/field/two_devices/ranks.py peer'
```
