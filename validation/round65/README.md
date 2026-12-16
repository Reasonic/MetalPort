# Wan scheduler and guidance controls

Use the verified [round 51 model and embeddings](../round51/README.md), original guided source output, [round 55 native control](../round55/README.md) and the round 64 runtime. The unchanged runtime uses the same suite log. Names encode shift, guidance and placement in that order.

```sh
set -e
mkdir -p outputs/round65 evidence/round65
export PYTHONPATH=.:.cache/t2v-env PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -B validation/round65/guided.py source 2-5 5-2 2-2
python -B validation/round65/guided.py dynamic 2-2 5-5
python -B validation/round65/inspect_clip.py
cp outputs/round64/tests.log outputs/round65/tests.log
python -B validation/round65/score.py
```

The [runner](guided.py) verifies all checkpoint files. Its callback records mean, standard deviation and maximum absolute latent value after each step. The [inspection script](inspect_clip.py) exports three frames per clip for direct visual review. Clipping counts channel values exactly at zero or one. Motion is the mean absolute difference between successive frames. The edge statistic compares differences at 16- and 32-pixel boundaries with other locations. These numbers do not certify visual quality. The recorded failures reflect inspection of these exact frames. [Results](../../evidence/round65/results.json)
