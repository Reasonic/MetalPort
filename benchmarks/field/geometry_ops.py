"""Run upstream geometric extension calls on MPS against their CPU wheels."""

import argparse, json
from pathlib import Path
import torch
import metalport


def main():
    import torch_cluster as tc
    import torch_spline_conv as sc

    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    torch.manual_seed(35788)
    rows = []
    with metalport.enable("mps") as state:

        def check(op, *xs):
            ref = op(*xs)
            y = op(*(t.to("mps") if torch.is_tensor(t) else t for t in xs))

            def flat(t):
                return t if isinstance(t, tuple) else (t,)

            errors = []
            for got, want in zip(flat(y), flat(ref), strict=True):
                assert got.is_mps
                got = got.cpu()
                if op == tc.radius:
                    # The CPU radius tree can visit neighbors in a different order.
                    def key(t):
                        return torch.sort(t[0] * len(xs[0]) + t[1]).values

                    got, want = key(got), key(want)
                torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
                errors.append(float((got - want).abs().max()) if got.numel() else 0.0)
            rows.append(dict(op=op.__name__, errors=errors))

        for n in (8, 17, 61):
            x = torch.randn(n, 4)
            for d in (1, 2, 3):
                pos = torch.rand(n, d)
                check(tc.grid_cluster, pos, torch.full((d,), 0.2))
                batch = torch.arange(n) // 5
                for idx in [None, batch]:
                    check(tc.radius, pos, pos, 0.55, idx, idx, n)
                for degree in (1, 2, 3):
                    sizes = torch.full((d,), 5, dtype=torch.long)
                    opened = torch.arange(d, dtype=torch.uint8) % 2
                    coords = torch.rand(n * 2, d)
                    coords[0] = 0
                    coords[1] = 1
                    edges = torch.randint(n, (2, len(coords)))
                    check(sc.spline_basis, coords, sizes, opened, degree)
                    check(
                        sc.spline_conv,
                        x,
                        edges,
                        coords,
                        torch.randn(5**d, 4, 7),
                        sizes,
                        opened,
                        degree,
                        True,
                        torch.randn(4, 7),
                        torch.randn(7),
                    )
        counts = {k: v for k, v in state.counts.items() if k.startswith("geometry/")}
        assert len(rows) == 81 and sum(counts.values()) == 108
        print(counts, max(max(t["errors"]) for t in rows))
        args.dest.write_text(
            json.dumps(
                dict(
                    torch=torch.__version__,
                    cluster=tc.__version__,
                    spline=sc.__version__,
                    counts=counts,
                    rows=rows,
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
