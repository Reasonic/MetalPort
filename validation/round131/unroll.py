"""Refine the fastest exact scheduling strategy from sweep.py."""

import torch
from sweep import linear_op, save, variant


def experiments(w, x):
    for fixed, u in (
        (False, 2),
        (False, 4),
        (False, 8),
        (False, 16),
        (True, 4),
        (True, 8),
        (True, 16),
    ):
        src = variant(w.size(1), fixed=fixed, unroll=u)
        yield (
            f"{'fixed' if fixed else 'variable'}_{u}",
            linear_op(torch.mps.compile_shader(src).project, w, x),
        )


if __name__ == "__main__":
    save(experiments)
