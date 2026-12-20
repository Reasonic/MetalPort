"""Test trusted aligned Triton exports with pinned decoder projections."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import random

import torch
from safetensors import safe_open

from metalport.benchmark import runtime_info
from metalport.compiler.session import TritonKernel
from metalport.runtime import Unsupported
from fetch_ports import DATA, LOCK, digest


def projections():
    result = {}
    for name in ("qwen", "qwen3", "gemma"):
        path = DATA / name / "model.safetensors"
        meta = LOCK[name]["files"][path.name]
        assert digest(path, meta["hash"]) == meta["digest"]
        with safe_open(path, framework="pt") as f:
            result[name] = [
                f.get_tensor(k)
                for k in sorted(f.keys())
                if k.endswith("self_attn.q_proj.weight")
            ]
        assert len(result[name]) > 0
    return result


def exercise(path, weights, count, seed):
    payload = json.loads(path.read_bytes())
    kernel = TritonKernel(payload)
    m, n, t = (kernel.constants[k] for k in ("M", "N", "T"))
    dtype = {"*fp16": torch.float16, "*bf16": torch.bfloat16}[payload["args"][0][1]]
    assert (
        payload.get("divisible_by_16") == ["A", "B", "K"]
        and "cp.async." in payload["llvm"]
    )
    source = Path(__file__).parent / "tiles" / "dot.py"
    assert sha256(source.read_bytes()).hexdigest() == payload["digest"]
    assert (
        path.stem
        == f"tile-{payload['args'][0][1][1:]}-{m}-{n}-{t}-{kernel.kernel.warps}-{kernel.stages}"
    )
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    results = Counter()
    worst = 0
    for iteration in range(count):
        case = (*weights, "integer")[iteration % 4]
        if case == "integer":
            k = t * rng.choice((1, 2, 3, 4, 5, 8, 16, 32, 64))
            x = torch.randint(-8, 9, (m, k), generator=gen).to(dtype)
            w = torch.randint(-8, 9, (k, n), generator=gen).to(dtype)
        else:
            layer = rng.choice(weights[case])
            start = rng.randrange(layer.shape[0] - n + 1)
            k = (
                layer.shape[1]
                if iteration % 8 < 4
                else t * rng.randint(1, layer.shape[1] // t)
            )
            w = layer[start : start + n, :k].T.contiguous().to(dtype)
            x = torch.randn((m, k), generator=gen).to(dtype)
        ref = x.double() @ w.double()
        a, b = x.to("mps"), w.to("mps")
        storage = torch.full((m * n + 8,), 23.0, device="mps")
        out = storage[4:-4]
        launch = kernel[(1,)]
        launch(a, b, out, k, m, n, t)
        actual = out.cpu().double().reshape(m, n)
        assert torch.equal(a.cpu(), x) and torch.equal(b.cpu(), w)
        assert storage[:4].tolist() == storage[-4:].tolist() == [23.0] * 4
        if case == "integer":
            assert torch.equal(actual, ref)
        else:
            err = float((actual - ref).norm() / ref.norm().clamp_min(1e-30))
            assert err < 1e-6, (path.name, case, k, iteration, err)
            worst = max(worst, err)
        results[case] += 1
        # One independent bad launch after each success. All argument
        # offsets and the scalar are checked again on every launch.
        short, other = a, b
        size = k
        if iteration % 5 == 0:
            short = a.flatten()[:-1]
        elif iteration % 5 == 1:
            other = b.flatten()[:-1]
        elif iteration % 5 == 2:
            size = k - 1
        elif iteration % 5 == 3:
            short = a.flatten()[1:]
        else:
            other = b.flatten()[1:]
        storage.fill_(13.0)
        try:
            launch(short, other, out, size, m, n, t)
        except Unsupported:
            assert torch.all(storage == 13.0)
        else:
            raise AssertionError((path, iteration, "invalid tile accepted"))
        results["rejected"] += 1
    return dict(
        name=path.stem,
        counts=dict(results),
        max_rel_l2=worst,
        shared=payload["shared"],
        artifact_sha256=sha256(path.read_bytes()).hexdigest(),
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exports", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--seed", type=int, default=20340320)
    a = p.parse_args()
    if not __debug__ or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0" or a.count < 8:
        p.error("Enable assertions, disable MPS fallback and use at least 8 trials")
    torch.set_num_threads(1)
    info = runtime_info(torch)
    weights = projections()
    records = []
    totals = Counter()
    paths = sorted(a.exports.glob("tile-*.json"))
    assert len(paths) == 36
    for i, path in enumerate(paths):
        record = exercise(path, weights, a.count, a.seed + i)
        records.append(record)
        totals.update(record["counts"])
        print(i + 1, path.stem, record["max_rel_l2"], dict(totals), flush=True)
    assert info == runtime_info(torch)
    a.output.write_text(
        json.dumps(
            dict(
                software=info,
                implicit_fallback=False,
                seed=a.seed,
                count=a.count,
                weights={
                    n: LOCK[n]["files"]["model.safetensors"]["digest"] for n in weights
                },
                records=records,
                totals=dict(totals),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
