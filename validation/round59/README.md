# Two-rank heterogeneous checkpoint inference

[Shared implementation](../../metalport/sharding.py) · [Layer controls](measure.py) · [Pretrained transfer](generate.py) · [Fault injection](failure.py)

Use PyTorch 2.9.1 with Gloo, safetensors, Transformers 4.57.3, the [Qwen2.5 0.5B Instruct checkpoint](../round22/README.md) and round 58 at .cache/round59/before/metalport. This is an explicit opt-in test on one Mac. The processes rendezvous via a temporary file and use the loopback network interface. Only rank zero uses MPS.

```sh
mkdir -p .cache/round59 outputs/round59 evidence/round59
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 GLOO_SOCKET_IFNAME=lo0
PYTHONPATH=.cache/round59/before python -B validation/round59/before.py
python -B validation/round59/probe.py
for task in measure generate; do
    for mode in source dynamic; do
        python -B "validation/round59/$task.py" "$mode" || exit 1
    done
done
python -B validation/round59/failure.py
PYTHONPATH=.cache/wan-mlx:.cache/t2v-env:. python -B -m unittest discover -s tests -v > outputs/round59/tests.log 2>&1
python -B validation/round59/score.py
```

Each rank hashes the same checkpoint file and materializes only its slice of three BF16 parameters as FP32 for the layer test. The layer controls load full matrices only after the distributed trials. Native and distributed timings are reported in that order. Gloo broadcasts the input over CPU buffers and sums partial results. Both ranks check their local outputs. Six warmed layer trials follow the first call.

Tests inject missing files, disagreement on tensor names, missing input, duplicate providers and failure of a local computation. A separate trial rejects different collective phases, then one worker leaves the group. On this version the other process waited for the configured timeout. A transport failure requires group teardown. The adapter does not restart missing workers.

For the generation transfer, a test module selects the split version of layer zero or the full MLP within an otherwise unchanged model. Rank zero retains the full control model. The small experiment does not save overall model memory. Eight-token outputs, full logits and three alternating warmed trials are recorded. A stale object must reject calls after teardown. This test does not run a second accelerator, NCCL or a second host.
