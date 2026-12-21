"""Exercise an unchanged torchsort package in an isolated project directory."""

import argparse, json, sys, hashlib
from pathlib import Path
import torch
import metalport
from metalport.compiler import use_compiler
from .project_survey import PROJECTS


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    torch.set_num_threads(1)
    torch.manual_seed(224902)
    result = {}
    with use_compiler(), metalport.enable("mps", root=root) as state:
        import torchsort

        assert Path(torchsort.__file__).is_relative_to(root)
        for b, n in ((1, 3), (3, 5), (2, 17), (4, 31), (7, 64), (11, 129)):
            for tied in (False, True):
                x = torch.randn(b, n)
                if tied:
                    x = x.round()
                y = torch.randn(b, n)
                grad = torch.randn(b, n)

                def check(name, fn, inputs):
                    baseline = fn("cpu")(*inputs)
                    actual = fn("cuda")(*[t.to("mps") for t in inputs])
                    assert actual.is_mps
                    actual = actual.cpu()
                    delta = float((actual - baseline).abs().max())
                    ok = torch.allclose(actual, baseline, atol=1e-5, rtol=1e-5)
                    item = result.setdefault(
                        name, dict(tests=0, passes=0, max_abs=0.0, misses=[])
                    )
                    item["tests"] += 1
                    item["passes"] += int(ok)
                    item["max_abs"] = max(delta, item["max_abs"])
                    if not ok:
                        item["misses"].append([b, n, tied])
                    print(name, b, n, tied, delta, ok, flush=True)
                    return baseline

                for mode in ("l2", "kl"):
                    for fn in (torchsort.soft_sort, torchsort.soft_rank):
                        check(
                            fn.__name__ + "_" + mode,
                            lambda device: lambda t: fn(t, regularization=mode),
                            [x],
                        )
                    key = "isotonic_" + mode
                    ref = check(
                        key,
                        vars(torchsort.ops)[key].__getitem__,
                        [x, y] if mode == "kl" else [x],
                    )
                    check(
                        key + "_backward",
                        vars(torchsort.ops)[key + "_backward"].__getitem__,
                        [x, ref, grad],
                    )
        counts = dict(state.counts)
    assert counts.get("compiler/llvm_metal") == sum(r["tests"] for r in result.values())
    files = {
        f: hashlib.sha256((root / f).read_bytes()).hexdigest()
        for f in (
            "setup.py",
            "torchsort/ops.py",
            "torchsort/isotonic_cuda.cu",
            "torchsort/isotonic_cpu.cpp",
        )
    }
    args.out.write_text(
        json.dumps(
            dict(
                commit=PROJECTS[-1][1],
                torch=torch.__version__,
                files=files,
                counts=counts,
                rows=result,
            ),
            indent=2,
        )
    )
    assert all(not r["misses"] for r in result.values())


if __name__ == "__main__":
    main()
