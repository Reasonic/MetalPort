# Does MetalPort run a new model?

**Five of five tested projects passed after changes to MetalPort.** On v0.21, all five stopped before producing predictions. With the new compiler and each project's requested precision, all five ran and four met the numerical checks. The fifth, Pythia, also met those checks with `--transformers-fp32`.

We chose one project for each [compiler area](../compatibility/README.md) and froze the [source revisions, weights, configurations and inputs](lock.json) before fixing the failures. None of these five were part of the earlier suite. We used the failures to improve MetalPort, so the final score measures progress on known cases. One additional pretrained model tested the attention changes after development.

[Measurements and failures](../../evidence/transfer/results.json) · [GPU harness](run.py) · [CPU references](check.py) · [Developer guide](../../GUIDE.md)

## What changed

| Project | Where v0.21 stopped | What ran on M5 | CPU agreement |
| --- | --- | --- | --- |
| [RWKV v4](https://github.com/BlinkDL/RWKV-LM/tree/2eebb381a6160837ac45896c60d6963ef3cda929/RWKV-v4) · U01 | CUDA build flags | C++ wrapper, caller-owned output and recurrent CUDA loop, 13 and 41 tokens | 54/54 top tokens and both losses |
| [GPT Ladder](https://github.com/mayank31398/ladder-residual-inference/tree/ea2e9e44be0c65bbbe2c7a49bfa12f19a9c1d0f1) · U02 | Liger import | Triton additions, RMS normalization and single-rank reductions, 11 and 37 tokens | 48/48 top tokens |
| [SSN](https://github.com/gabriel-cangucu/sat-series-superpixels/tree/365243b255c9a05c5d5374bb7503eee323042a70) · U03 | Inline binding in CUDA source | Three clustering steps on batches of one and two 32 × 32 images | 3,072/3,072 pixel labels and both association maps |
| [Neighborhood Attention Transformer](https://github.com/qwopqwop200/Neighborhood-Attention-Transformer/tree/bc640d20c9903effa532bfdd2d9f62c890770b48) · U04 | CuPy import | Cached kernel factories, ten RawKernel calls per image and local tensor exchange, 64 × 64 and 96 × 96 | Both class choices and both score vectors |
| [Pythia-70M deduped](https://huggingface.co/EleutherAI/pythia-70m-deduped/tree/e93a9faa9c77e5d09219f6c868bfc7a1bd65593c) · U07 | FlashAttention 2 dependency | Six compiled causal attention layers per input, 15 and 69 tokens | 84/84 top tokens with FP32 enabled |

All paths used the original upstream model files or installed Transformers classes. The harness supplies inputs, constructs models and calls their forward methods. It checks the pinned files before and after execution. MetalPort translates project calls in memory and supplies adapters. No model-specific patches or upstream files are shipped.

**Four small configurations used seeded weights.** RWKV has 195,008 parameters, Ladder 509,056, SSN 214,578 and NAT 1,234,098. These are architecture checks with synthetic inputs. They exercise full forward passes but say little about trained task quality, production sizes or repository setup scripts.

**Two checkpoints used pretrained weights.** Pythia has 70,426,624 parameters. After the original five, we added [SmolLM-135M](https://huggingface.co/HuggingFaceTB/SmolLM-135M/tree/1d461723eec654e65efdc40cf49301c89c0c92f4) with 134,515,008 parameters and a [separate pin](extra.json). Its Llama architecture uses 30 grouped-query attention layers. It passed with the same precision option. Both models have portable eager paths. The tested CUDA dependency comes from explicitly selecting FlashAttention 2.

## When precision matters

| Pretrained model | Requested precision vs FP32 CPU | With MetalPort FP32 vs FP32 CPU |
| --- | ---: | ---: |
| Pythia, FP16 | 59/84 | **84/84** |
| SmolLM, BF16 | 99/106 | **106/106** |

These are top token choices at positions in fixed random token sequences, with caching off. Each prediction used the same prefix as the reference. We did not generate free-running text or score language quality. Pythia had 41 positions with tied maximum scores at FP16. SmolLM had eight at BF16. Rounding can change the choice even if the overall score error is small. Exact top choices still allow small differences in logits.

```sh
metalport run --compiler --transformers-fp32 inference.py
```

Use this option if the added memory is acceptable. It promotes supported half-precision Transformers FlashAttention model loads. The default preserves the requested dtype. The comparison uses FP32 CPU eager attention. We did not run a CUDA reference and cannot attribute all differences to the attention kernel.

## Scope and pass criteria

The test ran on one 32 GB M5 with PyTorch 2.9.1, automatic MPS fallback disabled and inference mode enabled. The harness checks MPS placement, finite outputs, call counts and shapes. The CPU checks use explicit all-pairs RWKV weights, grouped causal attention, all-center clustering, indexed local attention and Transformers eager inference. Each floating output must have relative L2 error below 0.0001 for the small configurations or 0.01 for the pretrained checkpoints. Labels and top choices must match exactly. We developed these checks during the investigation.

The JSON includes one synchronized forward per input size. First calls may include compilation, including starting an offline Triton worker. Treat the times as diagnostics. They exclude checkpoint loading and provide no steady-state speed ranking.

- C++ launch wrappers support a restricted host call graph. Caller-provided outputs are staged and copied back after successful execution. Unsupported siblings such as a gradient kernel still fail when called. NVIDIA resource hints are discarded and the compiler keeps stricter math.
- The single-rank adapter handles explicit rank zero, world size one and summed reductions. It creates no NCCL process group. The sparse adapter materializes small scalar COO tensors on MPS, up to 2²⁴ dense elements.
- The CuPy adapter compiles a cached kernel on use. Direct local DLPack round trips can reuse the PyTorch tensor without exporting a foreign pointer.
- The Transformers integration was tested with 4.57.3 on unpadded causal inputs. Use a separate process per project. Arbitrary masks, training, multi-GPU execution and general CUDA support remain open.

## Reproduce

Use a trusted checkout and review upstream source before running it. The fetch step downloads roughly 700 MB including both checkpoints. Use Apple Clang with CUDA frontend support and Docker for the offline Triton worker. We used Python 3.13 on Apple silicon.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[compiler,cuda-source]' torch==2.9.1 torchvision==0.24.1 numpy==2.2.6 \
  scipy==1.16.3 scikit-image==0.26.0 transformers==4.57.3 safetensors==0.7.0 timm==1.0.22
python benchmarks/transfer/fetch.py
docker pull --platform linux/amd64 python@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1
python -m pip download --only-binary=:all: --no-deps --platform manylinux_2_27_x86_64 \
  --platform manylinux_2_28_x86_64 --python-version 311 --implementation cp --abi cp311 \
  --dest .cache/round118/linux triton==3.5.1
export PYTHONPATH="$PWD" PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
for project in rwkv ladder ssn nat pythia smollm; do
  python -B benchmarks/transfer/run.py "$project" verify fp32 || break
done
python benchmarks/transfer/check.py verify
python benchmarks/transfer/check.py verify extra
```

For the lower-precision controls, run the following. Both checks intentionally return a nonzero exit status on a mismatch and save their measurements first.

```sh
python -B benchmarks/transfer/run.py pythia requested
python -B benchmarks/transfer/run.py smollm requested
python benchmarks/transfer/check.py requested half
python benchmarks/transfer/check.py requested extra
```

To reproduce the original failures, use the **same harness** and put the tagged runtime first on the module search path. Each original failure produces a JSON record in `outputs/transfer1/before`.

```sh
mkdir -p .cache/transfer1/base
git archive v0.21 metalport | tar -x -C .cache/transfer1/base
for project in rwkv ladder ssn nat pythia; do
  PYTHONPATH="$PWD/.cache/transfer1/base" python -B benchmarks/transfer/run.py "$project" before
done
```

The [evidence bundler](report.py) also reads the verbose full unittest log and [compatibility benchmark](../compatibility/README.md) results from `outputs/transfer1/testB.log` and `outputs/transfer1/testB.json`. The v0.21 release verifier checks the exact source from that tag. Use that checkout when reproducing the release itself.
