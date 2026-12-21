"""Check the first five valid launches and preserve the upstream invalid sixth."""

import sys
from unittest.mock import patch

import torch

import metalport
from metalport.compiler import use_compiler
from metalport.compiler.block_ops import BlockKernel
from metalport.runtime import Unsupported

from . import ROOT, save, source


@torch.inference_mode()
def main(output):
    source("attention_fwd_triton1.py")
    sys.path.insert(0, str(ROOT))
    torch.manual_seed(753)
    rows = []
    original = BlockKernel.__getitem__

    def observe(self, grid):
        kernel = original(self, grid)

        def invoke(*args, **options):
            q, k, v, h, out = args[:5]
            kernel(*args, **options)
            assert q.shape == (2, 8, 1024, 128) and out.is_mps and options["BT"] == 32
            # Independent formulation. Mask the full score matrix to the end
            # of the current tile, then multiply once by V.
            x, y, z = (a.cpu().double().flatten(0, 1) for a in (q, k, v))
            mask = torch.arange(1024) // 32
            mask = mask[:, None] < mask[None, :]
            target = torch.cat(
                [
                    ((a @ b.T) / 128**0.5).masked_fill(mask, 0.0) @ c
                    for a, b, c in zip(x, y, z)
                ]
            )
            got = out.cpu().double().reshape(-1, 128)
            torch.testing.assert_close(got, target, rtol=2e-5, atol=1e-4)
            rows.append(
                dict(
                    store=options["STORE"],
                    branch=options["IFCOND"],
                    max_abs=float((got - target).abs().max()),
                )
            )

        return invoke

    torch.set_num_threads(2)
    with (
        use_compiler(triton_blocks=True),
        metalport.enable("mps", root=ROOT) as r,
        patch.object(BlockKernel, "__getitem__", observe),
    ):
        try:
            import attention_fwd_triton1  # noqa: F401
        except Unsupported as exc:
            if "Unmasked partial Triton block" not in str(exc):
                raise
        else:
            raise AssertionError("Invalid unmasked load was accepted")
        assert len(rows) == 5
    save(output, rows=rows, calls=dict(r.counts), rejected_length=1)


if __name__ == "__main__":
    main(sys.argv[1])
