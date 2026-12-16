# Wan 2.2 reconstruction control

Use the [pinned Wan 2.2 VAE](../round51/README.md), the [FastWan reference output](../round54/README.md) and a copy of the round 54 runtime in .cache/round55/before/metalport. The input is a real nine-frame generated clip in [-1,1]. Re-encode with posterior mode, decode the same latent without denoising and compare pixels on [0,1]. This is a native MPS diagnostic. It does not establish full text-to-video quality.

```sh
mkdir -p outputs/round55 evidence/round55
export PYTHONPATH=.:.cache/t2v-env PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1
python -B validation/round55/reconstruct.py
```

For the guided comparison, keep the exact round 51 BF16 source clip. Run the same configuration on native MPS and a source-mode variant with only the transformer precision changed to FP16. The suite log is shared with the identical round 54 runtime.

```sh
cp outputs/round54/tests.log outputs/round55/tests.log
python -B validation/round55/precision.py source
python -B validation/round55/precision.py native
python -B validation/round55/score.py
```
