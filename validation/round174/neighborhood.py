"""Independent unfold controls for the original SAN forward and gradient kernels."""

import torch
from torch.nn import functional as F
from common import setup, step, gpu, check


def reference(
    name, x, *other, kernel_size=3, stride=1, padding=1, dilation=1, pad_mode=1
):
    b, c, h, w = x.shape

    def patches(t):
        src = F.pad(t, (padding,) * 4, mode="reflect" if pad_mode else "constant")
        return F.unfold(src, kernel_size, dilation=dilation, stride=stride).view(
            b, c, kernel_size**2, -1
        )

    if name == "aggregation":
        (weights,) = other
        return (
            (patches(x) * weights.repeat(1, c // weights.size(1), 1, 1))
            .sum(2)
            .reshape(b, c, h, w)
        )
    return x.flatten(2).unsqueeze(2) - patches(other[0] if other else x)


class Saved:
    def save_for_backward(self, *args):
        self.saved_tensors = args


if __name__ == "__main__":
    with setup("SAN") as state:
        from lib.sa import functions as ops, functional as api

        for r in range(174, 186):
            grad = r >= 180
            name = ("subtraction", "subtraction2", "aggregation")[(r - 174) % 6 // 2]
            pad = r % 2
            mode = ("zeropad", "refpad")[pad]
            f = getattr(api, name)
            spec = getattr(ops, name.capitalize() + mode.capitalize())
            with step(
                state,
                r,
                "SAN " + name + " " + mode + (" backward" if grad else " forward"),
                "U04",
            ) as rows:
                for b, c, h, w, d in ((1, 4, 5, 7, 1), (2, 8, 9, 11, 2)):
                    with torch.inference_mode(False), torch.enable_grad():
                        x = torch.randn(b, c, h, w, requires_grad=True)
                        args = [x]
                        if name == "aggregation":
                            args.append(torch.randn(b, 2, 9, h * w, requires_grad=True))
                        if name == "subtraction2":
                            args.append(torch.randn_like(x, requires_grad=True))
                        ref = reference(
                            name, *args, padding=d, dilation=d, pad_mode=pad
                        )
                        dy = torch.randn_like(ref)
                        targets = torch.autograd.grad(ref, args, dy)
                    inputs = list(map(gpu, args))
                    if not grad:
                        y = f(*inputs, 3, 1, d, d, pad)
                        errors = [check(y, ref)]
                    else:
                        ctx = Saved()
                        ctx.needs_input_grad = (True,) * len(inputs) + (False,) * 4
                        y = spec.forward(ctx, *inputs, 3, 1, d, d)
                        out = spec.backward(ctx, gpu(dy))
                        errors = [check(y, ref)] + [
                            check(v, t)
                            for v, t in zip(out[: len(args)], targets, strict=True)
                        ]
                    rows.append(dict(shape=[b, c, h, w], dilation=d, errors=errors))
