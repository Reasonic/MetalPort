"""Small physical-peer benchmark. The independent oracle runs only in prepare."""

import gc
import hashlib
import json
import resource
import subprocess
import sys
import time
from metalport.peer import Link, pack, unpack
from pathlib import Path
import torch
import numpy as np

D = Path(".cache/rtx")
PROMPT = [2, 7, 5, 19]
FIXED = PROMPT + [17, 0, 11, 2, 23]


def sha(x):
    return hashlib.sha256(x).hexdigest()


def prepare():
    from benchmarks.field.rank_contract import weights

    w = weights()
    rng = torch.Generator().manual_seed(5107)

    def rand(*shape):
        return torch.randint(-4, 5, shape, generator=rng).float() / 16

    w.update(router=rand(16, 2), expert=rand(2, 2, 16, 16))
    files = []
    D.mkdir(parents=True, exist_ok=True)
    for rank in range(2):
        part = {
            k: (v if k in ("embed", "router") else v[rank]).numpy().copy()
            for k, v in w.items()
        }
        p = D / f"rank{rank}.npz"
        np.savez(p, **part)
        files.append(
            dict(
                rank=rank,
                sha=sha(p.read_bytes()),
                weights={k: sha(v.tobytes()) for k, v in part.items()},
            )
        )
    w = {k: v.double() for k, v in w.items()}
    controls = {}
    for mode in ("fixed", "generate", "experts"):
        logits = None
        tokens = []
        rows = []
        for i in range(9):
            token = (
                FIXED[i] if mode == "fixed" or i < len(PROMPT) else int(logits.argmax())
            )
            tokens.append(token)
            xs = w["embed"][tokens]
            q, k, v = torch.einsum("ti,hcid->chtd", xs, w["qkv"])
            y = torch.nn.functional.scaled_dot_product_attention(q[:, -1:], k, v)
            h = xs[-1] + torch.einsum("htd,hdi->i", y, w["out"])
            owner = -1
            if mode == "experts":
                owner = int((xs[-1] @ w["router"]).argmax())
                up, down = w["expert"][owner]
                h = h + torch.relu(xs[-1] @ up) @ down
            logits = h @ w["embed"].T
            rows.append(
                dict(
                    token=token,
                    next=int(logits.argmax()),
                    owner=owner,
                    logits=logits.tolist(),
                    cache=[
                        sha(pack(torch.stack([k[j], v[j]]).float()).encode())
                        for j in range(2)
                    ],
                )
            )
        controls[mode] = rows
    assert {row["owner"] for row in controls["experts"]} == {0, 1}
    (D / "oracle.json").write_text(json.dumps(dict(files=files, controls=controls)))


def memory(device):
    if device == "mps":
        return [
            torch.mps.current_allocated_memory(),
            torch.mps.driver_allocated_memory(),
        ]
    return [torch.cuda.memory_allocated(), torch.cuda.memory_reserved()]


class Rank:
    def __init__(self, rank, device, manifest, drop=False):
        self.rank = rank
        self.device = device
        f = D / f"rank{rank}.npz"
        assert sha(f.read_bytes()) == manifest["sha"] and manifest["rank"] == rank
        before = memory(device)
        with np.load(f, allow_pickle=False) as data:
            assert set(data.files) == set(manifest["weights"])
            self.w = {}
            for k in data.files:
                value = data[k]
                assert sha(value.tobytes()) == manifest["weights"][k]
                self.w[k] = torch.from_numpy(value).to(device)
                if drop and len(self.w) == 1:
                    sys.exit(75)
        expected = dict(
            embed=(24, 16),
            router=(16, 2),
            qkv=(3, 16, 8),
            out=(8, 16),
            expert=(2, 16, 16),
        )
        assert {k: tuple(x.shape) for k, x in self.w.items()} == expected
        self.info = dict(
            device=device,
            torch=torch.__version__,
            rank=rank,
            weights_bytes=sum(t.nbytes for t in self.w.values()),
            allocated_before=before,
            allocated_after=memory(device),
            hardware=torch.cuda.get_device_name()
            if device == "cuda"
            else subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip(),
            checkpoint=manifest,
        )
        self.clear()

    def clear(self):
        self.keys = []
        self.values = []
        self.owners = []
        self.peak = memory(self.device)[0]

    def step(self, token, moe):
        w = self.w
        x = w["embed"][token]
        q, k, v = (x @ w["qkv"]).unbind()
        self.keys.append(k)
        self.values.append(v)
        K, V = torch.stack(self.keys), torch.stack(self.values)
        y = ((q @ K.T / 8**0.5).softmax(-1) @ V) @ w["out"]
        owner = int((x @ w["router"]).argmax()) if moe else -1
        self.owners.append(owner)
        if owner == self.rank:
            up, down = w["expert"].unbind()
            y = y + torch.relu(x @ up) @ down
        self.peak = max(self.peak, memory(self.device)[0])
        return y

    def scores(self, t, combined):
        return (self.w["embed"][t] + combined) @ self.w["embed"].T

    def trace(self):
        k = torch.stack(self.keys)
        v = torch.stack(self.values)
        return [
            sha(pack(torch.stack((k[:i], v[:i]))).encode())
            for i in range(1, len(k) + 1)
        ]


def collect(x, other, rank):
    a, b = (x, other) if not rank else (other, x)
    return [b, a + b, torch.stack((a, b)), (a + rank) + (b + rank), other]


def peer(device):
    tag = None
    for seq, line in enumerate(sys.stdin.buffer):
        assert len(line) < 65536
        req = json.loads(line)
        if tag is None:
            tag = req["tag"]
        assert (req["tag"], req["seq"]) == (tag, seq)
        op = req["op"]
        if op == "load":
            drop = req["drop"]
            r = Rank(1, device, req["manifest"], drop == "load")
            result = r.info
        elif op == "collect":
            x = (torch.arange(12, device=device, dtype=torch.float32) + 17).reshape(
                3, 4
            )
            z = unpack(req["x"], (3, 4), device)
            if drop == "collect":
                sys.exit(75)
            result = [pack(a) for a in [x, *collect(x, z, 1)]]
        elif op == "start":
            r.clear()
            result = True
        elif op == "partial":
            if drop == "decode" and len(r.keys) == 5:
                sys.exit(75)
            token = req["token"]
            result = pack(r.step(token, req["moe"]))
        elif op == "scores":
            result = pack(r.scores(token, unpack(req["sum"], (16,), device)))
        elif op == "trace":
            result = dict(
                owners=r.owners,
                cache=r.trace(),
                memory=memory(device),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                peak_device_bytes=torch.cuda.max_memory_allocated()
                if device == "cuda"
                else r.peak,
            )
        else:
            raise ValueError(op)
        print(json.dumps(dict(tag=tag, seq=seq, value=result)), flush=True)


def run(left, right, mode, oracle):
    left.clear()
    link = isinstance(right, Link)
    if link:
        right.send("start")
        assert right.read()
        right.wait = 0
        right.size = 0
    else:
        right.clear()
    torch.mps.synchronize()
    start = time.perf_counter()
    choice = None
    snapshots = []
    for i in range(9):
        t = FIXED[i] if mode == "fixed" or i < len(PROMPT) else choice
        moe = mode == "experts"
        if link:
            right.send("partial", token=t, moe=moe)
        a = left.step(t, moe)
        b = unpack(right.read(), (16,), "mps") if link else right.step(t, moe)
        total = a + b
        if link:
            right.send("scores", sum=pack(total))
        scores = left.scores(t, total)
        choice = int(scores.argmax())
        remote = right.read() if link else pack(right.scores(t, total))
        snapshots.append((t, choice, scores, remote))
        if i + 1 == len(PROMPT):
            first = time.perf_counter()
    end = time.perf_counter()
    result = dict(
        first_ms=(first - start) * 1000,
        ms=(end - start) * 1000,
        decode_tps=(9 - len(PROMPT)) / (end - first),
        transport_wait_ms=right.wait * 1000 if link else 0,
        wire_bytes=right.size if link else 0,
    )
    local_trace = left.trace()
    if link:
        right.send("trace")
        trace = right.read()
    else:
        trace = dict(cache=right.trace(), owners=right.owners, memory=memory("mps"))
    errors = []
    for i, (t, choice, scores, remote) in enumerate(snapshots):
        row = oracle[i]
        assert (t, choice, left.owners[i]) == (row["token"], row["next"], row["owner"])
        assert trace["owners"][i] == row["owner"]
        assert [local_trace[i], trace["cache"][i]] == row["cache"]
        ref = torch.tensor(row["logits"], dtype=torch.float64)
        for vector in (scores.cpu(), unpack(remote, (24,), "cpu")):
            assert int(vector.argmax()) == choice
            torch.testing.assert_close(vector.double(), ref, rtol=1e-6, atol=1e-6)
            errors.append(float((vector - ref).abs().max()))
    result.update(
        max_error=max(errors),
        cache_matches=18,
        score_vectors=18,
        owners=trace["owners"],
        tokens=[s[1] for s in snapshots],
        sampled=left.peak,
        local_memory=memory("mps"),
        peer_memory=trace["memory"],
        peer_peak=trace.get("peak_device_bytes"),
    )
    return result


def controller(out, cmd):
    oracle = json.loads((D / "oracle.json").read_text())
    manifest = oracle["files"]
    for k in manifest[0]["weights"]:
        assert (manifest[0]["weights"][k] == manifest[1]["weights"][k]) == (
            k in ("embed", "router")
        )
    summary = dict(
        manifest=manifest,
        control=sha((D / "oracle.json").read_bytes()),
        exchange=["broadcast", "sum", "gather", "reduce_scatter", "send_recv"],
        losses=[],
        recoveries=[],
    )
    for drop in ("load", "collect", "decode", ""):
        if drop:
            link = Link(cmd)
            try:
                link.send("load", manifest=manifest[1], drop=drop)
                start = time.perf_counter()
                link.read()
                start = time.perf_counter()
                link.send("collect", x=pack(torch.arange(12, dtype=torch.float32)))
                link.read()
                start = time.perf_counter()
                run(
                    Rank(0, "mps", manifest[0]),
                    link,
                    "generate",
                    oracle["controls"]["generate"],
                )
            except EOFError:
                seconds = time.perf_counter() - start
                assert link.state == "failed"
                try:
                    link.send("start")
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("stale link reused")
                assert seconds < 20
                summary["losses"].append(
                    dict(phase=drop, detected_s=seconds, last_seq=link.seq - 1)
                )
            else:
                raise AssertionError("unexpected success")
            finally:
                assert link.close() == 75
        link = Link(cmd)
        try:
            link.send("load", manifest=manifest[1], drop="")
            left = Rank(0, "mps", manifest[0])
            remote = link.read()
            assert (
                remote["checkpoint"] == manifest[1]
                and remote["weights_bytes"] == left.info["weights_bytes"]
            )
            x = torch.arange(12, device="mps", dtype=torch.float32).reshape(3, 4)
            link.send("collect", x=pack(x))
            received = link.read()
            other = unpack(received[0], (3, 4), "mps")
            assert torch.equal(other, x + 17)
            actual = [pack(y) for y in collect(x, other, 0)]
            z = torch.arange(12, dtype=torch.float32).reshape(3, 4)
            for rank, items in enumerate([actual, received[1:]]):
                assert items == [
                    pack(t)
                    for t in (
                        z + 17,
                        z * 2 + 17,
                        torch.stack([z, z + 17]),
                        z * 2 + 17 + rank * 2,
                        z + (17 if rank == 0 else 0),
                    )
                ]
            for mode, control in oracle["controls"].items():
                row = run(left, link, mode, control)
                summary["recoveries"].append(
                    dict(after=drop or "fresh", mode=mode, **row)
                )
            if not drop:
                summary["workers"] = [left.info, remote]
                summary["paired"] = [
                    run(left, link, "experts", oracle["controls"]["experts"])
                    for _ in range(5)
                ]
                summary["peak_sampled_mps"] = max(
                    r["sampled"] for r in summary["paired"]
                )
            del left
            gc.collect()
        finally:
            assert link.close() == 0
        print("verified", drop or "clean", flush=True)
    # Single-device baseline starts after the last peer and its local weights exit.
    a, b = [Rank(i, "mps", m) for i, m in enumerate(manifest)]
    control = oracle["controls"]["experts"]
    run(a, b, "experts", control)
    summary["single"] = [run(a, b, "experts", control) for _ in range(5)]
    Path(out).write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.set_num_threads(1)
    with torch.inference_mode():
        if sys.argv[1] == "prepare":
            prepare()
        elif sys.argv[1] == "peer":
            peer(sys.argv[2])
        elif sys.argv[1] == "controller":
            controller(sys.argv[2], sys.argv[3:])
        else:
            raise ValueError("unknown role")
