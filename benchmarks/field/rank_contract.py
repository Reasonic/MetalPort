"""Two-process, one-host reference for sharded decode and collective transfers."""

from datetime import timedelta
import argparse, base64, hashlib, json, resource, tempfile
from pathlib import Path
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from metalport.collectives import staged_gloo
from metalport.runtime import Unsupported
from metalport.sharding import _interval
from .exchanges import exercise


def packed(t):
    t = t.detach().cpu().contiguous()
    return dict(
        shape=list(t.shape),
        dtype=str(t.dtype),
        bytes=base64.b64encode(t.numpy().tobytes()).decode(),
    )


def protocol(rank):
    parts = [
        torch.arange(12, dtype=torch.float32).reshape(3, 4) + 17 * r for r in range(2)
    ]
    rows = []

    def check(op, y, ref):
        assert torch.equal(y.cpu(), ref), op
        rows.append(dict(op=op, result=packed(y)))

    device = "mps"
    x = parts[rank].to(device)
    with staged_gloo():
        y = x.clone()
        dist.broadcast(y, src=1)
        check("broadcast", y, parts[1])
        y = x.clone()
        dist.all_reduce(y)
        check("all_reduce", y, sum(parts))
        y = [torch.empty_like(x) for _ in parts]
        dist.all_gather(y, x)
        check("all_gather", torch.stack(y), torch.stack(parts))
        y = torch.empty_like(x)
        dist.reduce_scatter_tensor(y, torch.cat((x, x + 1)))
        check("reduce_scatter", y, sum(parts) + 2 * rank)
        for bad in (
            lambda: dist.broadcast(x, src=rank),
            lambda: dist.all_reduce(
                x, op=dist.ReduceOp.MAX if rank else dist.ReduceOp.MIN
            ),
            lambda: dist.all_gather([x, torch.empty_like(x)], x),
            lambda: dist.reduce_scatter_tensor(y, x),
        ):
            before = x.clone(), y.clone()
            try:
                bad()
            except Unsupported:
                pass
            else:
                raise AssertionError("Accepted inconsistent rank operation")
            assert torch.equal(x, before[0]) and torch.equal(y, before[1])
    # Explicit host staging. Validate the peer layout before posting the send.
    for n in (12, 11):
        spec = [None, None]
        dist.all_gather_object(
            spec, (1 - rank, 29, n if rank else x.numel(), str(x.dtype))
        )
        if spec[0][1:] != spec[1][1:]:
            assert n == 11
            continue
        src = x.cpu()
        dst = torch.empty_like(src)
        if rank:
            dist.recv(dst, 0, tag=29)
            dist.send(src, 0, tag=29)
        else:
            dist.send(src, 1, tag=29)
            dist.recv(dst, 1, tag=29)
        check("send_recv_host_staged", dst.to(device), parts[1 - rank])
    return dict(
        input=packed(x),
        order=rows,
        rejected=[
            "root",
            "reduction",
            "overlap",
            "scatter_size",
            "peer_size_preflight",
        ],
    )


def weights():
    rng = torch.Generator().manual_seed(21871)
    shapes = {"embed": (24, 16), "qkv": (2, 3, 16, 8), "out": (2, 8, 16)}
    return {
        name: torch.randint(-4, 5, shape, generator=rng).float() / 16
        for name, shape in shapes.items()
    }


def manifest():
    w = weights()
    rows = []
    for r in (0, 1):
        a, b = _interval(2, r, 2)
        rows.append(
            dict(
                rank=r,
                replicas=["embed"],
                owned={name: [a, b] for name in ("qkv", "out")},
                bytes=sum(
                    t.element_size() * (t.numel() if name == "embed" else t[r].numel())
                    for name, t in w.items()
                ),
            )
        )
    verify(rows)
    return rows


def verify(rows):
    assert [r["rank"] for r in rows] == [0, 1]
    assert all(
        r["replicas"] == ["embed"] and set(r["owned"]) == {"qkv", "out"} for r in rows
    )
    for name in ("qkv", "out"):
        assert [r["owned"][name] for r in rows] == [[0, 1], [1, 2]]


def decode(rank):
    w = weights()
    tables = manifest()
    gpu = {
        name: (v if name == "embed" else v[rank]).clone().to("mps")
        for name, v in w.items()
    }
    assert (
        sum(t.numel() * t.element_size() for t in gpu.values()) == tables[rank]["bytes"]
    )
    # The full FP64 oracle stays on CPU and uses both heads at once.
    emb, proj, out = [t.double() for t in w.values()]
    keys = []
    values = []
    snapshots = []
    tokens = [2, 7, 5, 19, 17, 0, 11, 2, 23]
    with staged_gloo():
        for i, token in enumerate(tokens):
            x = gpu["embed"][token]
            q, k, v = (x @ gpu["qkv"]).unbind()
            keys.append(k)
            values.append(v)
            K, V = torch.stack(keys), torch.stack(values)
            partial = ((q @ K.T / 8**0.5).softmax(-1) @ V) @ gpu["out"]
            dist.all_reduce(partial)
            logits = (x + partial) @ gpu["embed"].T
            Q, ks, vs = torch.einsum("ti,hcid->chtd", emb[tokens[: i + 1]], proj)
            h = torch.nn.functional.scaled_dot_product_attention(Q[:, -1:], ks, vs)
            ref = (emb[token] + torch.einsum("htd,hdi->i", h, out)) @ emb.T
            assert torch.equal(K.cpu().double(), ks[rank]) and torch.equal(
                V.cpu().double(), vs[rank]
            )
            torch.testing.assert_close(logits.cpu().double(), ref, rtol=1e-6, atol=1e-6)
            assert int(logits.argmax()) == int(ref.argmax())
            snapshots.append(
                dict(
                    token=token,
                    k=packed(K),
                    v=packed(V),
                    logits=packed(logits),
                    reference=packed(ref),
                    mps_bytes=torch.mps.current_allocated_memory(),
                    driver_bytes=torch.mps.driver_allocated_memory(),
                )
            )
    return dict(
        manifest=tables[rank],
        snapshots=snapshots,
        max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def worker(rank, folder):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method="file://" + str(Path(folder) / "store"),
        timeout=timedelta(seconds=60),
    )
    try:
        with torch.inference_mode():
            p = protocol(rank)
            with staged_gloo():
                prior = exercise(rank, 2, 3, 321, "mps")
            row = dict(rank=rank, protocol=p, prior=prior, decode=decode(rank))
            (Path(folder) / str(rank)).write_text(json.dumps(row))
    finally:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        mp.spawn(worker, args=(folder,), nprocs=2)
        rows = [json.loads((Path(folder) / str(i)).read_text()) for i in range(2)]
    verify([r["decode"]["manifest"] for r in rows])
    w = weights()
    a.dest.write_text(
        json.dumps(
            dict(
                torch=torch.__version__,
                physical_devices=1,
                transport="Gloo",
                hashes={
                    k: hashlib.sha256(t.numpy().tobytes()).hexdigest()
                    for k, t in w.items()
                },
                unique_bytes=sum(t.numel() * 4 for t in w.values()),
                replica_overhead=w["embed"].numel() * 4,
                ranks=rows,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
