"""Unmodified generated CuPy kernels and multi-step forward wrappers."""

import torch
from common import setup, step, check, gpu


def reference(model, xs, v, reset, decay):
    voltages, spikes = [], []
    for x in xs:
        if model == "IF":
            h = v + x
        elif model == "QIF":
            h = v + 0.25 * (x + 0.5 * v * (v - 0.5))
        elif model == "EIF":
            h = v + 0.25 * (x - v + 0.25 * ((v - 0.75) / 0.25).exp())
        else:
            h = v + 0.25 * ((reset or 0.0) - v) + (0.25 if decay else 1.0) * x
        spike = (h >= 1.0).float()
        v = h - spike if reset is None else torch.where(spike.bool(), reset, h)
        spikes.append(spike)
        voltages.append(v)
    return torch.stack(spikes), torch.stack(voltages)


with setup(".") as state:
    from spikingjelly.activation_based import neuron_kernel as n

    r = 204
    for model, decay in (
        ("IF", None),
        ("LIF", True),
        ("LIF", False),
        ("ParametricLIF", True),
        ("QIF", None),
        ("EIF", None),
    ):
        for reset in (0.125, None):
            label = {True: "decay", False: "additive", None: ""}[decay]
            style = "soft" if reset is None else "hard"
            title = f"SpikingJelly {model} {label} {style} reset".replace("  ", " ")
            with step(state, r, title, "U04") as rows:
                for shape in ((4, 17), (9, 513), (3, 1031)):
                    x = torch.randint(-8, 32, shape).float() / 16
                    x[0, :2] = torch.tensor([5.0, 0.0])
                    v = torch.rand(shape[1]) * 0.25
                    args = {
                        "IF": (),
                        "LIF": (decay, 4.0),
                        "ParametricLIF": (gpu(torch.tensor([0.25])), decay),
                        "QIF": (4.0,),
                        "EIF": (4.0,),
                    }[model]
                    extra = {"QIF": (0.0, 0.5, 0.5), "EIF": (0.0, 0.75, 0.25)}.get(
                        model, ()
                    )
                    op = getattr(n, f"MultiStep{model}NodePTT")
                    spike, voltage = op.apply(
                        gpu(x), gpu(v), *args, 1.0, reset, *extra, False, None
                    )
                    s, z = reference(model, x, v, reset, decay)
                    assert 0 < int(s.sum()) < s.numel()
                    rows.append(
                        dict(
                            shape=list(shape),
                            errors=[check(spike, s, 0, 0), check(voltage, z)],
                        )
                    )
            r += 1
