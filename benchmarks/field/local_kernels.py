"""Correctness sweep of offline Triton exports and machine-only bit operations."""

import argparse, hashlib, json
from pathlib import Path
import torch
import metalport
from metalport.compiler import use_compiler
from metalport.compiler.session import TritonKernel
from metalport import cupy_ops as cp


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bits(root):
    rows = []
    for name in ("popc", "brev", "clz"):
        for width in (32, 64):
            dtype = torch.int32 if width == 32 else torch.int64
            for suffix in ("ptx", "cubin", "fatbin"):
                path = root / f"{name}{width}.{suffix}"
                if suffix != "ptx":
                    assert b".version " not in path.read_bytes()
                module = cp.RawModule(path=str(path))
                module.compile()
                op = module.get_function("unary")
                for count in (1, 7, 31, 32, 55, 64):
                    x = torch.randint(
                        -(2 ** (width - 2)), 2 ** (width - 2), (64,), dtype=dtype
                    )
                    x[:5] = torch.tensor(
                        [0, -1, 1, -(1 << (width - 1)), (1 << (width - 1)) - 1],
                        dtype=dtype,
                    )
                    y = torch.full(
                        (64,), -43, dtype=dtype if name == "brev" else torch.int32
                    )
                    ref = y.clone()
                    for j, v in enumerate(x[:count].tolist()):
                        v %= 1 << width
                        rev = int(f"{v:0{width}b}"[::-1], 2)
                        ref[j] = {
                            "brev": rev - (int(rev >= 1 << (width - 1)) << width),
                            "clz": width - v.bit_length(),
                            "popc": v.bit_count(),
                        }[name]
                    a, b = x.to("mps"), y.to("mps")
                    op((1,), (64,), (cp.asarray(a), cp.asarray(b), count))
                    assert torch.equal(b.cpu(), ref) and torch.equal(a.cpu(), x), (
                        path.name,
                        count,
                    )
                rows.append(dict(name=path.name, sha256=digest(path), launches=6))
                print(rows[-1])
    return rows


def tiles(root):
    rows = []
    for mode, stages in (
        ("tail", 1),
        ("tail", 2),
        ("tail", 3),
        ("stage", 2),
        ("stage", 3),
    ):
        path = root / f"{mode}-{stages}.json"
        blob = json.loads(path.read_text())
        assert blob["digest"] == digest(
            Path(__file__).parent
            / "tiles"
            / ("tail.py" if mode == "tail" else "dot.py")
        )
        kernel = TritonKernel(blob)[(1,)]
        shapes = (
            [
                (1, 1, 1),
                (3, 9, 33),
                (13, 15, 65),
                (16, 16, 16),
                (7, 11, 93),
                (0, 3, 1),
                (5, 4, 0),
            ]
            if mode == "tail"
            else [(16, 16, k) for k in (16, 32, 48, 80, 256)]
        )
        for m, n, k in shapes * 3:
            x = torch.randint(-6, 7, (max(m, 1), max(k, 1))).half()
            y = torch.randint(-6, 7, (n, max(k, 1))).half()
            b = y if mode == "tail" else y.T.contiguous()
            a, b = x.to("mps"), b.to("mps")
            storage = torch.full((max(m * n, 1) + 8,), 43.0, device="mps")
            out = storage[4:-4]
            if mode == "tail":
                kernel(a, b, out, m, n, k, 16)
            else:
                kernel(a, b, out, k, 16, 16, 16)
            ref = torch.full_like(storage.cpu(), 43.0)
            ref[4 : 4 + m * n] = (
                (x[:m, :k].double() @ y[:, :k].double().T).reshape(-1).float()
            )
            assert torch.equal(storage.cpu(), ref) and torch.equal(a.cpu(), x), (
                mode,
                m,
                n,
                k,
            )
        rows.append(
            dict(
                name=path.name,
                sha256=digest(path),
                launches=len(shapes) * 3,
                async_ops=blob["llvm"].count("cp.async."),
            )
        )
        print(rows[-1])
    return rows


def tune(root):
    from metalport.compiler.tune import Autotuner
    from metalport.runtime import Unsupported

    class Offline:
        def geometry(self, grid, args, opts):
            n = args[1]
            if opts["T"] <= 0:
                raise Unsupported("Empty tile")
            return ((n + opts["T"] - 1) // opts["T"],)

        def prepare(self, grid, args, opts):
            kernel = variants[opts["T"]]
            return kernel, grid, dict(X=args[0], N=args[1], T=opts["T"])

    variants = {}
    for width in (32, 64):
        blob = json.loads((root / f"increment-{width}.json").read_text())
        assert blob["digest"] == digest(Path(__file__).parent / "tiles/increment.py")
        variants[width] = TritonKernel(blob)
        assert variants[width].kernel.parameters[0][0] == "inout"
    tuner = Autotuner(Offline(), [dict(T=t) for t in (0, 32, 64)])
    rows = []
    for n in (17, 64, 127, 193):
        x = torch.arange(n, device="mps", dtype=torch.float32)
        for i in range(4):
            tuner[(1,)](x, n)
            assert torch.equal(x.cpu(), torch.arange(n) + i + 1)
        scores = list(tuner.timings.values())[-1]
        assert {idx for _, idx in scores} == {1, 2}
        rows.append(
            dict(
                size=n,
                valid=len(scores),
                applications=4,
                cache_hits=3,
                winner=tuner.configs[min(scores)[1]],
            )
        )
    assert len(tuner.cache) == len(rows)
    return rows


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("mode", choices=("bits", "tiles", "tune"))
    args = p.parse_args()
    torch.manual_seed(592813)
    with use_compiler(), metalport.enable("mps", root=args.root.resolve()):
        rows = {"bits": bits, "tiles": tiles, "tune": tune}[args.mode](
            args.root.resolve()
        )
    args.dest.write_text(json.dumps(dict(torch=torch.__version__, rows=rows), indent=2))


if __name__ == "__main__":
    main()
