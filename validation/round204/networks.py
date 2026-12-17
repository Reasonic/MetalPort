"""Full forward passes, including recurrent state, with the upstream CuPy backend."""

from copy import deepcopy
import torch
from common import setup, step, check, gpu

cases = [
    ("MNISTNet", 1, 28, "QIF"),
    ("NMNISTNet", 2, 32, "QIF"),
    ("CIFAR10Net", 3, 32, "QIF"),
    ("CIFAR10DVSNet", 2, 128, "QIF"),
    ("DVSGestureNet", 2, 128, "QIF"),
    ("MNISTNet", 1, 28, "EIF"),
    ("CIFAR10Net", 3, 32, "EIF"),
    ("DVSGestureNet", 2, 128, "EIF"),
]

with setup(".") as state:
    from spikingjelly.activation_based import neuron, functional
    from spikingjelly.activation_based.model import parametric_lif_net as nets

    for r, (name, channels, size, kind) in enumerate(cases, 216):
        with step(state, r, f"SpikingJelly {name} with {kind}", "U04") as rows:
            node = getattr(neuron, kind + "Node")
            cpu = getattr(nets, name)(
                channels=4, spiking_neuron=node, store_v_seq=True
            ).eval()
            # Avoid a silent all-zero classifier on untrained spiking networks.
            for layer in cpu.modules():
                if isinstance(layer, (torch.nn.BatchNorm2d, torch.nn.Linear)):
                    layer.bias.uniform_(0.25, 2.25)
            functional.set_step_mode(cpu, "m")
            model = deepcopy(cpu).to("mps")
            functional.set_backend(model, "cupy", node)
            for frames in (3, 2):
                x = torch.randn(frames, 1, channels, size, size) * 4
                ref = cpu(x)
                assert ref.max() > ref.min()
                out = model(gpu(x))
                errors = [check(out, ref)]
                assert torch.equal(out.cpu().argmax(-1), ref.argmax(-1))
                for a, b in zip(model.modules(), cpu.modules()):
                    if isinstance(a, node):
                        assert a.backend == "cupy"
                        errors.append(check(a.v_seq, b.v_seq))
                assert len(errors) > 2
                rows.append(
                    dict(
                        shape=list(x.shape),
                        errors=errors,
                        vote_range=[float(ref.min()), float(ref.max())],
                        winners=ref.argmax(-1).flatten().tolist(),
                    )
                )
