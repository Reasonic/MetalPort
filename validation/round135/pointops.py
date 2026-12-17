"""Exercise every exported function from the original Point Transformer extension."""

from pathlib import Path
import json
import os
import sys
import time

import torch
import metalport
from metalport.compiler import use_compiler
from metalport.extension_ops import load
from metalport.runtime import Unsupported
from metalport.benchmark import runtime_info

ROOT = Path(".cache/round135/app/lib/pointops/src")


@torch.inference_mode(False)
@torch.enable_grad()
def check(module, n, m, k, c, w):
    results = {}

    @torch.inference_mode()
    def run(name, args, expected, init=None):
        inputs = [a.to("mps") if isinstance(a, torch.Tensor) else a for a in args]
        if init is None:
            init = [torch.zeros_like(r) for r in expected]
        outputs = [a.to("mps") for a in init]
        fn = getattr(module, name)
        start = time.perf_counter()
        assert fn(*inputs, *outputs) is None
        torch.mps.synchronize()
        ms = (time.perf_counter() - start) * 1000
        errors = []
        for got, ref in zip(outputs, expected, strict=True):
            got = got.cpu()
            torch.testing.assert_close(got, ref, rtol=2e-5, atol=2e-5)
            errors.append(float((got - ref).abs().max()))
        for a, t in zip(inputs, args):
            if isinstance(a, torch.Tensor):
                assert torch.equal(a.cpu(), t)
        results[name] = dict(max_abs=errors, first_ms=ms)
        print(name, errors, flush=True)

    x = torch.randn(n, c, requires_grad=True)
    y = torch.randn(m, c, requires_grad=True)
    idx = torch.randint(n, (m, k), dtype=torch.int32)
    position = torch.randn(m, k, c, requires_grad=True)
    weights = torch.randn(m, k, w, requires_grad=True)
    coeff = torch.randn(m, k)

    def compare(op, a, b, z, params):
        run(op + "_forward_cuda", a, [z.detach()])
        grad = torch.randn_like(z)
        refs = torch.autograd.grad(z, params, grad)
        run(op + "_backward_cuda", b(grad), refs)

    compare(
        "grouping", [m, k, c, x.detach(), idx], lambda g: [m, k, c, g, idx], x[idx], [x]
    )
    compare(
        "interpolation",
        [m, c, k, x.detach(), idx, coeff],
        lambda g: [m, c, k, g, idx, coeff],
        (x[idx] * coeff[..., None]).sum(1),
        [x],
    )
    compare(
        "subtraction",
        [m, k, c, y.detach(), x.detach(), idx],
        lambda g: [m, k, c, idx, g],
        y[:, None] - x[idx],
        [y, x],
    )
    args = [m, k, c, w, x.detach(), position.detach(), weights.detach(), idx]
    z = ((x[idx] + position) * weights[:, :, torch.arange(c) % w]).sum(1)
    compare("aggregation", args, lambda g: [*args, g], z, [x, position, weights])

    lengths = [n, n - 1]
    counts = [m, m - 1]
    clouds = [torch.randn(size, 3) for size in lengths]
    queries = [torch.randn(size, 3) for size in counts]
    offset = torch.tensor(lengths).cumsum(0, dtype=torch.int32)
    new = torch.tensor(counts).cumsum(0, dtype=torch.int32)
    distances = []
    indices = []
    samples = []
    temps = []
    base = 0
    for cloud, query in zip(clouds, queries):
        d = ((query[:, None] - cloud) ** 2).sum(-1)
        values, ids = d.topk(k, largest=False)
        distances.append(values)
        indices.append(ids.int() + base)
        selected = [0]
        tmp = torch.full((len(cloud),), 1e10)
        for _ in range(len(query) - 1):
            tmp = tmp.minimum((cloud - cloud[selected[-1]]).square().sum(-1))
            selected.append(int(tmp.argmax()))
        samples.extend([base + i for i in selected])
        temps.append(tmp)
        base += len(cloud)
    run(
        "knnquery_cuda",
        [sum(counts), k, torch.cat(clouds), torch.cat(queries), offset, new],
        [torch.cat(indices), torch.cat(distances)],
    )
    ref = torch.tensor(samples, dtype=torch.int32)
    run(
        "furthestsampling_cuda",
        [len(clouds), n, torch.cat(clouds), offset, new],
        [torch.cat(temps), ref],
        [torch.full((sum(lengths),), 1e10), torch.zeros_like(ref)],
    )
    return results


def main():
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise ValueError("Disable fallback")
    torch.manual_seed(135)
    paths = sorted(ROOT.rglob("*.cpp")) + sorted(ROOT.rglob("*.cu"))
    rows = []
    with use_compiler(), metalport.enable("mps") as state:
        start = time.perf_counter()
        module = load("pointops", paths)
        compile_ms = 1000 * (time.perf_counter() - start)
        for shape in [(17, 7, 3, 8, 2), (41, 16, 8, 17, 4), (129, 23, 16, 32, 8)]:
            results = check(module, *shape)
            assert set(vars(module)) == set(results) and len(results) == 10
            rows.append(dict(shape=shape, results=results))
        x = torch.randn(128, 3, device="mps")
        q = torch.randn(1, 3, device="mps")
        n = torch.tensor([128], device="mps", dtype=torch.int32)
        m = torch.tensor([1], device="mps", dtype=torch.int32)
        idx = torch.full((101,), -1, dtype=torch.int32, device="mps")
        dist = torch.full((101,), -1.0, device="mps")
        try:
            module.knnquery_cuda(1, 101, x, q, n, m, idx, dist)
        except Unsupported as exc:
            assert "out of bounds" in str(exc)
            assert torch.all(idx == -1) and torch.all(dist == -1)
            rollback = str(exc)
        else:
            raise AssertionError("Local heap bounds ignored")
        calls = dict(state.counts)
    report = dict(
        runtime=runtime_info(torch),
        rollback=rollback,
        calls=calls,
        rows=rows,
        compile_ms=compile_ms,
    )
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
