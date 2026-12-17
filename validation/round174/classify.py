"""Full upstream SAN classifiers with a CPU unfold reference on identical weights."""

from common import setup, step, gpu, check
from neighborhood import reference
import torch
from copy import deepcopy
from functools import partial


def control(net):
    model = deepcopy(net)
    for layer in model.modules():
        kind = type(layer).__name__.lower()
        if kind in ("subtraction", "subtraction2", "aggregation"):
            layer.forward = partial(
                reference,
                kind,
                kernel_size=layer.kernel_size[0],
                padding=layer.padding[0],
                pad_mode=layer.pad_mode,
            )
    return model


with setup("SAN") as state:
    from model.san import san

    for kind in (0, 1):
        with step(
            state,
            186 + kind,
            "SAN " + ("pairwise" if not kind else "patchwise") + " classifier",
            "U04",
        ) as rows:
            net = san(kind, (2, 1, 2, 4, 1), [3, 7, 7, 7, 7], 1000).eval()
            x = torch.randn(1, 3, 128, 128)
            ref = control(net)(x)
            y = net.to("mps")(gpu(x))
            error = check(y, ref, 1e-4, 1e-4)
            assert torch.equal(y.cpu().topk(5).indices, ref.topk(5).indices)
            rows.append(
                dict(
                    params=sum(p.numel() for p in net.parameters()),
                    shape=list(x.shape),
                    errors=[error],
                    top5=ref.topk(5).indices.tolist()[0],
                )
            )
