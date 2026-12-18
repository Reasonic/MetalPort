# Three-expert compatibility review

The review began from commit `b433272` on a single Apple M5. Each expert proposed work and reviewed a proposal from another area. This is the working record of the decisions.

## Discussion

**Compiler expert** recommended compiling whole operator families through the existing checked LLVM backend. At the starting revision the PTX reader rejected five bit operations the backend already handles. Tensor postprocessing in extension wrappers and constant expressions in Triton are other small gaps with broad uses.

**Runtime expert** recommended replaying multi-output ATen operations and keeping CuPy masks on the device. Reductions and routing often need values and indices together. Local Gloo tests can check more of the sharding protocol.

**Model and numerical correctness expert** found a mismatch between eager score programs and exported attention. Dynamic fusion should use the same scalar operations, preserve changing masks and compare against eager output at different sequence lengths. The expert also identified an existing DeepSeek routing near tie in the reduced model.

## Decisions after cross-review

- **U11** · Tensor tuples need one typed graph output per schema return. Preserve the separate Tensor-list path. A top-k selection of length k can index the entire source axis. Never infer a bound of k for those indices.
- **U07** · Prove fusion by checking the graph and counting actual Metal dispatches. Keep visible probability tensors and unsupported score programs on the rejection path. Test fully masked rows.
- **U03** · Only allow host tensor operations on initialized tensors under the existing allocation budget. Exercise a real checked kernel launch with each wrapper.
- **U02** · Fold literal defaults and globals without executing Python expressions. Check even the unselected branch for unsupported names and calls. Count a pass only after a real Triton export and Metal launch.
- **U01 and U17** · Check finite inputs and integer boundary values separately. Verify PTX syntax with the offline assembler. The assembly checks cannot establish SASS or driver parity.
- **U04** · Build masks from resident arrays and scalar literals with explicit dtype restrictions. Keep implicit host reads blocked. The incomplete upstream solver in the separate 199/200 panel still needs source repair.
- **U16 and U15** · Require all ranks to agree on operation, dtype and shape before staging data. Keep the existing PRODUCT rejection check. A two-process CPU/MPS test cannot certify independent accelerators or NCCL.
- **P15** · Recheck the existing layer-six expert-routing near tie without changing tolerances or forcing expert selection. The complete 671B checkpoint needs substantially more storage and memory than this Mac has.
- **U12** · An exported graph can be tested locally. Closing TensorRT requires a real engine, execution and matching reference outputs on supported NVIDIA hardware.

## Results on Apple M5

**50 of 50 targeted failures resolved** on installed MetalPort 0.33 development wheels with PyTorch 2.9.1 and 2.14.0. Each round represents one distinct failing operation or integration case. Related compiler and runtime changes were implemented together. We measured the baseline on PyTorch 2.9.1. The [case ledger](../../evidence/field/council.json) records the original errors, runtime hashes, and checks per build. The tests use 130 input variants per build with implicit MPS fallback disabled. This is a development panel. It measures correctness on selected failures and gives no estimate of speed or coverage on unseen models.

| Item | Rounds | Checks per build | What changed |
| --- | ---: | ---: | --- |
| U01 · CUDA C++ | 4 | 12 | FP32 fast cosine and three logarithms lower through Clang and LLVM. Finite inputs checked against CPU PyTorch at three sizes. |
| U02 · Triton | 5 | 10 | Conditionals, chained comparisons, boolean operations, inversion and negation in literal expressions. Real Triton exports and Metal launches on 17 and 253 elements. |
| U03 · Extensions | 7 | 21 | ReLU, sigmoid, tanh, exp, log, abs and reciprocal square root on initialized FP32 tensors. Each test wrapper passes a slice through a tensor operation and a CUDA kernel. |
| U04 · CuPy | 5 | 10 | Threshold, interval, difference, finite and invalid-value masks compared with NumPy in FP16 and FP32. |
| U07 · Fused attention | 10 | 30 | Five unary functions, two one-sided clamps, scaled add/subtract and ELU in exported attention. Each graph fused once and dispatched three times at changing batch and sequence lengths, including fully masked rows. |
| U11 · ATen replay | 9 | 27 | Top-k, stable sort, max, min, cumulative extrema, variance/mean, standard deviation/mean and aminmax. Both outputs match eager MPS exactly after input changes, including ties. Storage addresses stay fixed. |
| U16 · Local sharding | 5 | 10 | AND, OR and XOR all-reduce plus list and tensor reduce-scatter on int32 and int64. Gloo explicitly stages the data on CPU. |
| U17 · PTX | 5 | 10 | 32- and 64-bit population counts and bit reversals plus 32-bit leading zeros. Exact integer reference checks include zero, negative and boundary values. NVIDIA ptxas accepted all five programs for SM89. |

The CUDA and extension checks use absolute tolerance 1e-6 and relative tolerance 3e-6. The dynamic attention checks use 4e-6 absolute and 2e-5 relative tolerance, matching NaN locations. The harness verifies that the exported graph no longer contains the original matmul and softmax and checks the Metal dispatch count. The [guard tests](../../tests/test_council.py) cover invalid constant expressions, mixed dtypes, uninitialized tensor reads and incorrect index bounds. In particular, overwriting indices through an identity view invalidates the bounds for every alias. Mismatched or floating bitwise collectives fail before writes, and a subsequent valid sum succeeds.

### Pretrained classifier integration

We reused the [seven pretrained torchvision classifiers](PORTFOLIO.md#full-classifier-replay) and added top-five ranking and a gather to each capture. All seven previously stopped at `aten.topk.default`. **42 of 42 replays matched eager MPS exactly**, including every logit, class ID, score and gathered value. Each model used three changed random images at 224 × 224 on each build. The Python model ran once during capture. This tests the ranking pipeline at one shape. It does not measure classification accuracy.

### DeepSeek routing control

We separately repeated the [known near tie](README.md#local-ranks) on the starting build with 30,885,248 random parameters, seed 316000, absorbed attention, sigmoid routing and prompt 81. With two local ranks, compensated RMS reduced relative logit error from 5.486e-4 to 8.773e-7. With four, it fell from 5.486e-4 to 8.375e-7. All five tokens matched even in the failed runs. The layer-six route difference disappeared under compensation. Naive attention alone still failed with two ranks.

The compensated variant passed prompts 96 through 111 at both rank counts, with maximum error below 1.41e-6. The original threshold remains 1e-4. A [larger earlier study](EXTENDED.md#reduced-deepseek-and-local-communication) found six failures with compensation and five with the default across 2,960 batches. Compensation remains experimental. This control adds no points to the 50 cases.

### Regression suites

The installed package completed 893 tests per build with zero failures. PyTorch 2.9.1 passed 892 and skipped one. PyTorch 2.14.0 passed 857 and skipped 36. Skips are excluded from pass counts. Run `python -m unittest discover -s tests` in each environment.

## What could unblock the remaining work

| Area | Next test or dependency |
| --- | --- |
| U11, U07 | Combine variable-length routing, top-k and attention in one exported model. Prove output shapes and index bounds across the advertised shape range. Check unhandled mutations and all visible intermediates against eager execution. Fixed ATen replay and dynamic attention remain separate paths. |
| U01, U02, U03 | Compare complete upstream kernels and wrappers against their original CUDA executions. Prioritize new control flow, indirect calls and external library dependencies using the failure traces. |
| U04 | Obtain an authoritative caller and valid solver source for [case 5](../cupy/RESTORED.md). NVRTC also rejects the pinned source. The unedited score remains 199/200. |
| U17 | Group the remaining 379 rejected SM89 binaries by first unsupported instruction and test the decoded operands against disassembly and NVIDIA output. PTX changes do not increase the standalone cubin count. |
| P15 | Record expert selection margins and intermediate activations on the larger failure panel before changing numerical defaults. Full pretrained validation needs the weights and a machine that can run them. |
| U16, U15 | Repeat the same agreement and recovery tests across independent GPUs. Collect reference outputs and failure behavior with actual NCCL. |
| U12 | Capture a real TensorRT engine, optimization profiles, input buffers and reference outputs on NVIDIA hardware before comparing execution. |

## Reproduce

Verify the checked-in ledger using only Python or run the panel from the repository root. Use the [compiler prerequisites](../compatibility/README.md) including the locked Triton 3.5.1 Linux wheel and Docker image. The Triton worker runs offline. Classifier weights require a matching torchvision installation and a one-time download with `--fetch`.

```sh
python -m benchmarks.field.verify_council
export PYTORCH_ENABLE_MPS_FALLBACK=0
export GLOO_SOCKET_IFNAME=lo0
out=outputs/council
mkdir -p "$out"
python -m benchmarks.field.council "$out/main.json"
python -m benchmarks.field.council_ranks "$out/main-ranks.json"
python -m benchmarks.field.portfolio_models "$out/main-models.json" --ranking --fetch
```

Use `--items U07 U11` with the first GPU command for a quick graph and attention run without Docker. To recreate the ledger, repeat the three GPU commands with the prefix `alternate` for the second PyTorch build and `base` using the starting package. Keep the new benchmark scripts in all runs. Put the installed package first in `PYTHONPATH` and set `PYTHONSAFEPATH=1` to avoid importing the source tree. The baseline commands exit with failures after writing the reports.

Run the following controls with the starting package and the [local rank prerequisites](README.md#local-ranks). The three uncompensated controls intentionally retain their failure exit status.

```sh
routing_trial() {
  name=$1
  shift
  python -m benchmarks.field.ranks "$out/$name" --seed 316000 --mode dynamic --dim 384 --layers 8 --collectives 16 --trace "$@"
}
routing_trial tie0 --world 2 --count 1 --offset 81
routing_trial tie1 --world 2 --count 1 --offset 81 --compensated
routing_trial tie2 --world 2 --count 1 --offset 81 --attention naive
routing_trial fourbase --world 4 --count 1 --offset 81
routing_trial fourfix --world 4 --count 1 --offset 81 --compensated
routing_trial guard2 --world 2 --count 16 --offset 96 --compensated
routing_trial guard4 --world 4 --count 16 --offset 96 --compensated
python -m benchmarks.field.verify_council --combine "$out" --report "$out/local.json"
```
