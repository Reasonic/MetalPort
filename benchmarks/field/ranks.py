"""Multi-rank validation of reduced upstream DeepSeek-V3 on one physical Mac."""

import argparse
from contextlib import ExitStack, nullcontext
import hashlib
import json
import os
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import metalport
from benchmarks.frontier.distributed import prior, sequence
from benchmarks.frontier.fetch import deepseek
from metalport.benchmark import runtime_info
from metalport.collectives import rank_reader, staged_gloo
from metalport.compensated import CompensatedRMS
from metalport.runtime import Unsupported


def exercise(rank, world, count, seed):
    gen = torch.Generator().manual_seed(seed)
    for i in range(count):
        part = torch.randint(
            -12, 13, (1 + i % 5, 1 + (i * 19) % 135), generator=gen
        ).float()
        dtype = (torch.float32, torch.bfloat16, torch.float16)[i % 3]
        x = (part + rank).to("mps", dtype)
        whole = (world, *part.shape) if i % 2 else (world * part.size(0), part.size(1))
        y = torch.empty(whole, device="mps", dtype=dtype)
        dist.all_gather_into_tensor(y, x)
        expected = torch.stack([part + j for j in range(world)]).view(whole)
        torch.testing.assert_close(y.cpu().float(), expected, rtol=0, atol=0)
        z = torch.empty_like(x)
        dist.reduce_scatter_tensor(z, y + rank)
        torch.testing.assert_close(
            z.cpu().float(),
            world * (part + rank) + world * (world - 1) // 2,
            rtol=0,
            atol=0,
        )
        root = i % world
        dist.broadcast(x, root)
        torch.testing.assert_close(x.cpu().float(), part + root, rtol=0, atol=0)
        # Simulate a sparse expert router. Each source emits a different
        # number of tokens per destination, including empty ranks.
        counts = torch.randint(0, 5, (world, world), generator=gen)
        if i % 5 == 0:
            counts.fill_(2)
        if i % 5 == 1:
            counts[0].zero_()
        if i % 5 == 2:
            counts[:, 1].zero_()
        if i % 5 == 3:
            counts.zero_()
        dtype = (
            torch.float32,
            torch.float16,
            torch.bfloat16,
            torch.int64,
            torch.int32,
        )[i % 5]
        width = 1 + (i * 37) % 129
        send = counts[rank].tolist()
        receive = counts[:, rank].tolist()
        chunks = [
            [
                torch.randint(0, 128, (int(n), width), generator=gen).to(dtype)
                for n in row
            ]
            for row in counts
        ]
        source = torch.cat(chunks[rank])
        want = torch.cat([row[rank] for row in chunks])
        before = source.to("mps")
        out = torch.full((len(want) + 2, width), -1, dtype=dtype, device="mps")
        dist.all_to_all_single(
            out[1:-1], before, *(() if i % 5 == 0 else (receive, send))
        )
        assert torch.equal(out[1:-1].cpu(), want) and torch.equal(before.cpu(), source)
        assert (out[[0, -1]].cpu() == -1).all()
        parts = list(before.split(send))
        results = [torch.empty((n, width), dtype=dtype, device="mps") for n in receive]
        dist.all_to_all(results, parts)
        assert torch.equal(torch.cat([t.cpu() for t in results]), want)
        assert torch.equal(before.cpu(), source)
        dt = torch.int64 if i % 2 else torch.int32
        ids = torch.arange(7, dtype=dt, device="mps") + rank
        all_ids = torch.empty((world, 7), dtype=dt, device="mps")
        dist.all_gather_into_tensor(all_ids, ids)
        exact = torch.arange(7, dtype=dt) + torch.arange(world, dtype=dt)[:, None]
        assert torch.equal(all_ids.cpu(), exact)
        gathered = [torch.empty_like(ids) for _ in range(world)]
        dist.all_gather(gathered, ids)
        assert torch.equal(torch.stack(gathered).cpu(), exact)
        dist.broadcast(ids, root)
        assert torch.equal(ids.cpu(), exact[root])
    x = torch.full((2, 5), rank, device="mps", dtype=torch.float32)
    y = torch.full((world, 2, 5), -1.0, device="mps")
    split = [2] * world
    wrong = split.copy()
    wrong[0], wrong[1] = 1, 3
    tokens = torch.full((2 * world, 5), rank, dtype=torch.float32, device="mps")
    target = y.view(-1, 5)
    chunks = [tokens[:2]] * world
    valid = [torch.empty_like(x) for _ in range(world)]
    invalid = [
        lambda: dist.all_to_all([x] * world if rank else valid, chunks),
        lambda: dist.all_to_all(valid, chunks[1:] if rank else chunks),
        lambda: dist.all_to_all(valid, [tokens[:1]] * world if rank else chunks),
        lambda: dist.all_to_all(valid, chunks)
        if rank
        else dist.all_to_all_single(target, tokens),
        lambda: dist.all_to_all(valid, [x.int()] * world if rank else chunks),
        lambda: dist.all_to_all(valid, [x[:1], *chunks[1:]]),
        lambda: dist.all_to_all(valid, [x] * world, async_op=True),
        lambda: dist.all_to_all_single(
            target, tokens, wrong if rank == 0 else split, split
        ),
        lambda: dist.all_to_all_single(target, tokens, [0] * world, split),
        lambda: dist.all_to_all_single(tokens, tokens),
        lambda: dist.all_to_all_single(target, tokens, async_op=True),
        lambda: dist.all_to_all_single(target, tokens)
        if rank
        else dist.broadcast(x, 0),
        lambda: dist.all_to_all_single(target, tokens if rank else tokens.int()),
        lambda: dist.all_gather_into_tensor(y.view(-1, 5) if rank else y, x),
        lambda: dist.reduce_scatter_tensor(x, y[:1] if rank else y),
        lambda: dist.broadcast(x, rank),
        lambda: dist.broadcast(x, 0) if rank else dist.reduce_scatter_tensor(x, y),
        lambda: dist.all_gather_into_tensor(y, y[0]),
        lambda: dist.reduce_scatter_tensor(y[0], y),
        lambda: dist.broadcast(x, 0, async_op=True),
    ]
    for f in invalid:
        try:
            f()
        except Unsupported:
            assert (x == rank).all() and (y == -1).all() and (tokens == rank).all()
        else:
            raise AssertionError("unsafe call accepted")
    dist.broadcast(x, 0)
    assert x.count_nonzero() == 0
    return dict(valid=count * 8 + 1, rejected=len(invalid))


def track(network, kind, log):
    def record(layer):
        def save(module, inputs, result):
            log.append(
                (
                    layer,
                    result[1].detach().clone(),
                    inputs[0].detach().clone(),
                    module.weight,
                )
            )

        return save

    return [
        op.register_forward_hook(record(name))
        for name, op in network.named_modules()
        if isinstance(op, kind)
    ]


def worker(rank, path, a):
    torch.set_num_threads(1)
    src = deepseek()
    assert prior.prior.SRC.resolve() == src
    world = a.world
    report = dict(
        software=runtime_info(torch),
        model_source=hashlib.sha256((src / "model.py").read_bytes()).hexdigest(),
        world=world,
        rank=rank,
        physical_gpus=1,
        seed=a.seed,
        placement=a.mode,
        implicit_fallback=False,
        random_weights=True,
        attention=a.attention,
        prompts=[],
    )
    start = time.monotonic()
    with (
        torch.inference_mode(),
        metalport.enable("mps", root=src, placement=a.mode) as state,
    ):
        m, _ = prior.prior.upstream()
        m.attn_impl = a.attention
        cfg = m.ModelArgs(
            dim=a.dim,
            inter_dim=2 * a.dim,
            moe_inter_dim=a.dim // 2,
            n_layers=a.layers,
            n_dense_layers=1,
            n_heads=8,
            n_routed_experts=16,
            n_shared_experts=2,
            n_activated_experts=4,
            n_expert_groups=2,
            n_limited_groups=1,
            score_func=a.router,
            vocab_size=512,
            q_lora_rank=64,
            kv_lora_rank=64,
            qk_nope_head_dim=32,
            qk_rope_head_dim=16,
            v_head_dim=32,
            max_seq_len=144,
            max_batch_size=3,
        )
        torch.manual_seed(a.seed)
        base = m.Transformer(cfg).eval().float()
        for t in base.parameters():
            if t.ndim > 1:
                t.normal_(0, 0.02)
        report.update(
            dim=a.dim,
            layers=a.layers,
            router=a.router,
            compensated=a.compensated,
            ordered_rows=a.ordered_rows,
            parameters=sum(p.numel() for p in base.parameters()),
        )
        controls = []
        traces = []
        handles = track(base, m.Gate, traces) if a.trace else []
        report["offset"] = a.offset
        for i in range(a.offset, a.offset + a.count):
            g = torch.Generator().manual_seed(a.seed + 1 + i)
            prompt = torch.randint(
                0, 512, (1 + i % 3, (1, 7, 16, 31, 64, 97, 128)[i % 7]), generator=g
            )
            y, ids = sequence(base, prompt)
            assert torch.isfinite(y).all()
            controls.append((prompt, y, ids, list(traces)))
            traces.clear()
        for handle in handles:
            handle.remove()
        with torch.inference_mode(False):
            dist.init_process_group(
                "gloo",
                rank=rank,
                world_size=world,
                init_method="file://" + path,
                timeout=timedelta(seconds=150),
            )
        try:
            with (
                staged_gloo(),
                CompensatedRMS() if a.compensated else nullcontext(),
                ExitStack() as stack,
            ):
                report["collectives"] = exercise(rank, world, a.collectives, a.seed)
                net = m.Transformer(cfg).eval().float()
                read = rank_reader(net, base.state_dict().__getitem__, rank, world)
                net.load_state_dict({k: read(k) for k in net.state_dict()}, strict=True)
                net.to("mps")
                if a.ordered_rows:
                    from metalport.ordered_rows import ordered_row_projections

                    options = {"balanced": True} if a.balanced_rows else {}
                    report["balanced_rows"] = a.balanced_rows
                    report["replicated_bytes"] = stack.enter_context(
                        ordered_row_projections(net, m.RowParallelLinear, **options)
                    )
                assert m.world_size == world and m.rank == rank
                report["local_parameters"] = sum(p.numel() for p in net.parameters())
                handles = track(net, m.Gate, traces) if a.trace else []
                for j, (x, ref, ids, expected) in enumerate(controls, a.offset):
                    out, pred = sequence(net, x.to("mps"))
                    err = float((out - ref).norm() / ref.norm())
                    report["prompts"].append(
                        dict(
                            index=j,
                            shape=list(x.shape),
                            reference=ids.tolist(),
                            predicted=pred.tolist(),
                            relative=err,
                            match=torch.equal(pred, ids),
                        )
                    )
                    if a.trace:
                        delta = []
                        for k, (
                            (layer, left, x1, w1),
                            (name, right, x2, w2),
                        ) in enumerate(zip(expected, traces, strict=True)):
                            assert name == layer
                            cpu = right.cpu()
                            mismatch = (left.sort(1).values != cpu.sort(1).values).any(
                                1
                            )
                            for row in mismatch.nonzero().flatten().tolist():

                                def margin(inp, weight):
                                    logits = torch.mv(
                                        weight.cpu().double(), inp[row].cpu().double()
                                    )
                                    top = logits.view(2, -1).amax(1)
                                    return float(top[0] - top[1])

                                delta.append(
                                    dict(
                                        index=k,
                                        layer=layer,
                                        row=row,
                                        ref=left[row].tolist(),
                                        actual=cpu[row].tolist(),
                                        cpu_group_margin=margin(x1, w1),
                                        local_group_margin=margin(x2, w2),
                                        activation_error=float(
                                            (x1[row] - x2[row].cpu()).abs().max()
                                        ),
                                    )
                                )
                        traces.clear()
                        report["prompts"][-1]["route_changes"] = delta
                        report["prompts"][-1]["per_step"] = [
                            float((a1 - b1).norm() / b1.norm())
                            for a1, b1 in zip(out, ref)
                        ]
                    if not rank and j % 10 == 0:
                        print(
                            j + 1, round(time.monotonic() - start, 2), err, flush=True
                        )
                for handle in handles:
                    handle.remove()
                report["calls"] = dict(state.counts)
                if a.ordered_rows:
                    assert (
                        report["calls"]["collectives/ordered_row"]
                        == a.count * 5 * 2 * a.layers
                    )
        finally:
            dist.destroy_process_group()
    report["elapsed"] = time.monotonic() - start
    assert report["software"] == runtime_info(torch)
    (a.dest / f"rank-{rank}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--world", type=int, default=4, choices=(2, 4))
    p.add_argument("--seed", type=int, default=313000)
    p.add_argument("--mode", default="source", choices=("source", "dynamic"))
    p.add_argument("--attention", default="absorb", choices=("absorb", "naive"))
    p.add_argument("--router", default="sigmoid", choices=("sigmoid", "softmax"))
    p.add_argument("--dim", type=int, default=256, choices=(128, 256, 384, 512))
    p.add_argument("--layers", type=int, default=4, choices=range(2, 9))
    p.add_argument("--count", type=int, default=7)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--compensated", action="store_true")
    p.add_argument(
        "--ordered-rows",
        action="store_true",
        help="Gather inputs and replicate row weights to preserve projection order",
    )
    p.add_argument(
        "--balanced-rows",
        action="store_true",
        help="Use one owner per ordered projection and broadcast the result",
    )
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--collectives", type=int, default=20)
    a = p.parse_args()
    if a.balanced_rows:
        a.ordered_rows = True
    assert (
        __debug__
        and 0 < a.count <= 500
        and a.collectives > 0
        and torch.backends.mps.is_available()
    )
    assert (
        os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
        and os.environ.get("GLOO_SOCKET_IFNAME") == "lo0"
    )
    a.dest.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(worker, args=(str(Path(d) / "store"), a), nprocs=a.world)
    rows = [json.loads(p.read_text()) for p in sorted(a.dest.glob("rank-*.json"))]
    assert len(rows) == a.world and all(
        r["prompts"] == rows[0]["prompts"] for r in rows
    )
    failed = [
        step["index"]
        for step in rows[0]["prompts"]
        if not step["match"] or step["relative"] >= 1e-4
    ]
    print(
        rows[0]["parameters"],
        len(rows[0]["prompts"]),
        len(failed),
        rows[0]["collectives"],
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
