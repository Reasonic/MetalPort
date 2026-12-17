"""Swin-Transformer's window partition and merge against independent controls."""

from common import setup, step, gpu, check
from neighborhood import Saved
import torch


def split(x, k, shift):
    b, h, w, c = x.shape
    x = x.roll((shift, shift), (1, 2))
    return x.reshape(b, h // k, k, w // k, k, c).transpose(2, 3).reshape(-1, k, k, c)


def merge(x, b, h, w, c, k, shift):
    return (
        x.reshape(b, h // k, w // k, k, k, c)
        .transpose(2, 3)
        .reshape(b, h, w, c)
        .roll((shift, shift), (1, 2))
    )


with setup("Swin-Transformer/kernels/window_process") as state:
    import window_process as m

    for r, topic in enumerate(
        ("partition", "partition backward", "merge square grids", "merge backward"), 200
    ):
        with step(state, r, "Swin " + topic, "U03") as rows:
            for b, h, w, c, k, s in [
                (1, 6, 6, 17, 3, 1),
                (2, 14, 14, 384, 7, 3),
                (1, 4, 4, 1024, 2, 0),
                (1, 8, 12, 72, 4, 2),
            ]:
                for dtype in (torch.float16, torch.float32):
                    x = torch.randn(b, h, w, c, dtype=dtype)
                    z = torch.randn(b * h * w // k**2, k, k, c, dtype=dtype)
                    if r == 202 and h != w:
                        # The published merge uses nH for a row stride where nW is needed.
                        # Report that disagreement separately, without fixing the input file.
                        result = m.WindowProcessReverse.apply(gpu(z), b, h, w, c, s, k)
                        mismatches = int(
                            (result.cpu() != merge(z, b, h, w, c, k, s)).sum()
                        )
                        assert mismatches > 0
                        # Reproduce the address used by the unedited CUDA source.
                        ids = torch.arange(b * h * w // (k * k)).view(b, h // k, w // k)
                        wrong = ids[:, :, :1] + torch.arange(w // k)
                        wrong -= torch.arange(h // k).view(1, -1, 1) * (w // k - h // k)
                        check(result, merge(z[wrong.flatten()], b, h, w, c, k, s), 0, 0)
                        rows.append(
                            dict(
                                shape=list(x.shape),
                                dtype=str(dtype),
                                upstream_mismatches=mismatches,
                            )
                        )
                        continue
                    ctx = Saved()
                    f = m.WindowProcess if r <= 201 else m.WindowProcessReverse
                    sign = -s if r <= 201 else s
                    y = f.forward(ctx, gpu(x if r <= 201 else z), b, h, w, c, sign, k)
                    if r in (201, 203):
                        y = f.backward(ctx, gpu(z if r == 201 else x))[0]
                    ref = (
                        split(x, k, -s)
                        if r in (200, 203)
                        else merge(z, b, h, w, c, k, s)
                    )
                    rows.append(
                        dict(
                            shape=list(x.shape),
                            dtype=str(dtype),
                            errors=[check(y, ref, 0, 0)],
                        )
                    )
