"""Original Liger loss kernels with padded rows, dynamic loops and constexpr modes."""

from common import root, setup, step, check, gpu
from metalport.compiler import compile_triton
import torch
import sys


def kernel(file, name):
    return compile_triton(
        root / "Liger-Kernel/src/liger_kernel/ops" / (file + ".py"),
        name,
        command=sys.argv[3:] or [sys.executable, "validation/round121/offline.py"],
    )


with setup("Liger-Kernel") as state:
    for r, task in [
        (167, "KL divergence"),
        (168, "scaled KL gradients"),
        (169, "total variation and masked labels"),
    ]:
        with step(state, r, "Liger " + task, "U02") as rows:
            for n, cols in ((3, 47), (7, 131)):
                stride = cols + 5
                p = torch.randn(n, cols).softmax(-1)
                q = torch.randn(n, cols).softmax(-1)
                q[0, :3] = p[0, :3]

                def pad(x):
                    return torch.nn.functional.pad(x, (0, 5), value=-2.0)

                def tensor():
                    return gpu(torch.full((n, stride), -2.0))

                a, b = gpu(pad(p.log())), gpu(pad(q))
                opts = {"num_warps": 1}
                errors = []
                if r == 167:
                    f = kernel("kl_div", "_kldiv_kernel_forward")
                    for log in (False, True):
                        y = tensor()
                        args = [
                            a,
                            stride,
                            gpu(pad(q.log())) if log else b,
                            stride,
                            y,
                            stride,
                            cols,
                            1e-8,
                            32,
                            0,
                        ]
                        if log:
                            args.append(True)
                        f[(n,)](*args, **opts)
                        errors.append(check(y, pad(q * (q.log() - p.log()))))
                elif r == 168:
                    f = kernel("kl_div", "_kldiv_kernel_backward_scaled")
                    y = tensor()
                    f[(n,)](
                        b,
                        stride,
                        gpu(torch.tensor([1.75])),
                        y,
                        stride,
                        cols,
                        0.25,
                        32,
                        False,
                        True,
                        **opts,
                    )
                    errors.append(check(y, pad(-q * 1.75 * 0.25)))
                    y = tensor()
                    kernel("kl_div", "_kldiv_kernel_backward")[(n,)](
                        b, stride, y, stride, cols, 32, **opts
                    )
                    errors.append(check(y, pad(-q)))
                else:
                    labels = torch.arange(n, dtype=torch.int32)
                    labels[1] = -100
                    y, g = tensor(), tensor()
                    f = kernel("tvd", "_tv_distance_kernel")
                    f[(n,)](
                        gpu(pad(p)),
                        stride,
                        b,
                        stride,
                        y,
                        stride,
                        g,
                        stride,
                        gpu(labels),
                        -100,
                        cols,
                        0.5,
                        32,
                        True,
                        0,
                        **opts,
                    )
                    valid = (labels != -100)[:, None]
                    errors.extend(
                        [
                            check(y, pad((p - q).abs() * 0.5 * valid)),
                            check(g, pad((p - q).sign() * 0.25 * valid)),
                        ]
                    )
                rows.append(dict(shape=[n, cols], errors=errors))
