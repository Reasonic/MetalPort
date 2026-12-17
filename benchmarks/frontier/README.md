# What still needs work on Apple silicon?

**[Latest M5 results](../cupy/RESTORED.md)** · U01 and U03 reached 200/200. CuPy reached 199/200 with caller inputs. The original run at `47efe37` follows.

[Compatibility checklist](../../CHECKLIST.md#seven-partial-items) · [CuPy details](../cupy/README.md) · [Original 400-case suite](../compatibility/README.md)

Each of the seven partial areas now has three milestones. A covers the reviewed core. B asks how well it extends to a larger test on this Mac. C covers the remaining general capability. This is a development benchmark. B is complete when all its stated checks pass. These are local acceptance criteria, not a third-party certification.

## Results on Apple M5

The 10-core M5 has 32 GiB of unified memory. Both the previous [local build](../../evidence/round204/m5.json) and the [updated build](../../evidence/frontier/m5.json) used PyTorch 2.9.1 on macOS 26.6.2. Implicit MPS fallback was disabled. The baseline used the wheel from commit `79d9217` with the current harness. No entry that passed the previous 200-case tests regressed.

| B milestone | Required | Previous | Current | Status |
| --- | --- | ---: | ---: | --- |
| P15 · Reduced DeepSeek-V3 | 20 prompt batches and identical greedy IDs on each rank | — | [20/20](../../evidence/frontier/source/rank-0.json) | Passed locally |
| U01 · CUDA C++ | 200 Metal builds and all 40 wrapper executions | [150](../../evidence/frontier/before/U01.json) | [183](../../evidence/frontier/U01.json) | 17 builds open |
| U02 · Triton | 200 pointwise programs with numerical checks | [198](../../evidence/frontier/before/U02.json) | [200](../../evidence/frontier/U02.json) | Passed |
| U03 · Extensions | Resolve 200 sets of exports and pass all 40 executions | [116](../../evidence/frontier/before/U03.json) | [152](../../evidence/frontier/U03.json) | 48 wrappers open |
| U04 · CuPy | 200 Metal builds, 42 numerical checks and 20 classifiers | [68](../../evidence/cupy/before.json) | [138](../../evidence/cupy/kernels.json) | 62 builds open |
| U07 · Attention | 200 mask, layout and precision checks | [200](../../evidence/frontier/before/U07.json) | [200](../../evidence/frontier/U07.json) | Passed |
| U16 · Sharding | 200 collectives, invalid-call checks and peer recovery | — | [200/200](../../evidence/frontier/dynamic/rank-1.json) and [recovery](../../evidence/frontier/dynamic/loss-2.json) | Passed locally |

The two distributed tests have no matched old-wheel run. They measure current behavior. Four B milestones pass. All seven broader C milestones remain open. A full checkpoint and physically independent accelerators need additional hardware. The other failures include software limitations that can still be addressed on Apple silicon.

### Source translation versus execution

- **U01 and U03** use the same [200 KernelBench samples](cuda.json). These are generated CUDA solutions, not 200 independently trained models. There are 164 new sources and 36 overlaps with earlier tests. On the 164 new sources, device builds improved from 114 to 147 and extension resolution from 81 to 117. U01 isolates the named kernel and preceding helpers. It builds a Metal pipeline without executing unreviewed launchers. U03 loads the literal binding declarations and checks all requested callable exports. It can reject unknown build options and may defer checks until launch. Eight U01 failures involve unresolved or overloaded entries and seven involve preprocessing. U03 still rejects types, shape-vector manipulation, some tensor methods and unhandled LLVM operations.
- **Execution** uses [20 reviewed new wrappers](numerical.py) through their original host code, at two sizes each. They improved from [22/40](../../evidence/frontier/before/wrappers.json) to [40/40](../../evidence/frontier/wrappers.json), repeated with the [installed wheel](../../evidence/frontier/wheel-wrappers.json). They are one shared test of U01 and U03. Each pass needs an LLVM-to-Metal launch, unchanged inputs and CPU agreement within 0.00003 absolute and relative tolerance. Common widths are 17 and 131. Entry 21 divides the feature count by 256 with no tail loop. Initial widths 17 and 131 failed. The reported runs use 256 and 512 on both builds. With the final compiler, both off-contract widths were rejected for incomplete output coverage. The source remains unchanged.
- **U02** uses [200 KernelBook entries](triton.json) from 200 repositories. Original JIT functions are exported by pinned Linux Triton in a networkless Docker container. MetalPort runs exported programs against independently evaluated NumPy results. A missing pair of bitwise operators in the reference accounted for two early failures. The corrected baseline already includes that fix. The remaining gain comes from two-lane control flow. This does not cover arbitrary JIT, training, shared-memory schedules or autotuning.
- **U04** uses a separate [CuPy corpus and classifier benchmark](../cupy/README.md). The 21 numerically checked entries passed both sizes. The full networks passed in both placements. Kernel and application counts measure different things.

### Attention and distributed inference

**U07** runs [200 distinct deterministic configurations](run.py) across ten mask or score families. FP32 reference attention uses the same rounded inputs and checks both log-sum-exp and maxima. Relative L2 error must stay below 0.000005 for FP32, 0.001 for FP16 or 0.008 for BF16. This is a correctness test.

The [decoder check](decoders.py) also runs 20 Transformers families with seeded two-layer weights, left padding and a 53-token prompt followed by 7 and 1 cached tokens. It compares valid logits and 2,360 top choices against eager MPS in [source](../../evidence/frontier/decoders-source.json) and [dynamic](../../evidence/frontier/decoders-dynamic.json) placement. Eighteen families used MetalPort FlexAttention. StableLM and Persimmon lack that upstream interface, so the harness selects native SDPA and reports its calls separately. These are application controls, not 20 compiled FlexAttention successes.

**P15 and U16** run the original DeepSeek-V3 Transformer with four reduced layers, 3,875,584 seeded parameters and two Gloo processes sharing one M5. Both ranks compare logits to one CPU model at relative error below 0.0001 and match all 150 generated IDs per placement. The collective tests alternate sum and gather with 1–200 elements across FP32, FP16 and BF16. They also reject five invalid operations. A separate three-process run drops the middle peer and checks both survivors for failed operations, untouched buffers, recovery and restoration. See [source](../../evidence/frontier/source/) and [dynamic](../../evidence/frontier/dynamic/) reports. This tests host-staged communication and recovery. It cannot establish multi-GPU scaling, NCCL behavior or full 671B inference.

### Regression checks

The [unit test record](../../evidence/frontier/validation.json) covers the checkout and installed wheel. Both passed the [original 400 cases](../../evidence/frontier/compatibility.json) with seed 234033. [Qwen](../../evidence/frontier/generate.json) reproduced the earlier 32 generated IDs and logits digest with and without packed linear layers. The [community benchmark](../../evidence/frontier/m5.md) reproduced the previous FastWan MP4 digest. Timings can vary across runs.

## Reproduce on Apple silicon

From the repository root, `python3 -m benchmarks.frontier.verify` audits the committed evidence offline using only the standard library. It checks fixture identities, source and wheel agreement, regressions, dispatch counts and both placements. It does not rerun inference.

To regenerate the inputs, use native Python 3.13, Clang with the CUDA frontend and Docker with Linux amd64 emulation for Triton export. Review downloaded sources before running the model harnesses. They import third-party Python. The compiler input manifests contain hashes and locations. Model weights are generated locally.

```sh
python -m pip install 'torch==2.9.1' 'torchvision==0.24.1' 'transformers==4.57.3' \
  'numpy==2.2.6' 'pyarrow==24.0.0' 'llvmlite==0.48.0' '.[compiler,cuda-source]' \
  'addict==2.4.0' 'yapf==0.43.0' 'termcolor==2.5.0' packaging pyyaml Pillow opencv-python einops
python -m pip download --only-binary=:all: --no-deps --platform manylinux_2_27_x86_64 \
  --python-version 311 --implementation cp --abi cp311 --dest .cache/conformance 'triton==3.5.1'
docker pull --platform linux/amd64 python@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1
python -m benchmarks.frontier.fetch
python -m benchmarks.cupy.run --fetch
python -m validation.round174.fetch
python -m validation.round204.fetch
```

Run the tests offline once the inputs are ready. Each runner writes individual results. Inspect the JSON for failures even if the command exits normally. The build sweeps deliberately retain rejections. To run only one compilation suite, append its ID to `benchmarks.frontier.run` after the destination.

```sh
export PYTHONPATH="$PWD" PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 GLOO_SOCKET_IFNAME=lo0
out=outputs/local
python -m benchmarks.frontier.run "$out"
python -m benchmarks.frontier.numerical "$out/wrappers.json"
python -m benchmarks.cupy.run "$out/kernels.json"
python -m benchmarks.cupy.numerical "$out/numerical.json"
for mode in source dynamic
do
  python -m benchmarks.cupy.models "$out/models-$mode.json" --mode "$mode"
  python -m benchmarks.frontier.decoders "$out/decoders-$mode.json" --mode "$mode"
  python -m benchmarks.frontier.distributed "$out/$mode" --mode "$mode"
done
```

For an installed wheel, prepend its installation directory to `PYTHONPATH` and invoke `python -P -m` so the checkout cannot shadow it. The [community benchmark](../community/README.md) measures performance separately.
