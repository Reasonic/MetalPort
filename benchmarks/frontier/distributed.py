"""P15-B and U16-B. Two local Gloo ranks share one physical MPS device."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import metalport
from benchmarks.frontier.fetch import deepseek
from metalport.benchmark import runtime_info
from metalport.collectives import rank_reader, staged_gloo
from validation.round120 import failures
from validation.round120 import transformer120 as prior


def sequence(net, prompt):
    tokens = prompt
    outputs = []
    for i in range(5):
        y = net(
            tokens if i == 0 else tokens[:, -1:], 0 if i == 0 else tokens.shape[1] - 1
        )
        assert y.device == prompt.device
        tokens = torch.cat((tokens, y.argmax(-1, keepdim=True)), 1)
        outputs.append(y)
    return torch.stack(outputs).cpu(), tokens[:, -5:].cpu()


def worker(rank, path, dest, mode):
    torch.set_num_threads(2)
    data = dict(
        rank=rank,
        mode=mode,
        physical_gpus=1,
        implicit_fallback=False,
        software=runtime_info(torch),
        prompts=[],
        collectives=[],
    )
    src = prior.prior.SRC
    assert src.resolve() == deepseek()
    data["source"] = hashlib.sha256((src / "model.py").read_bytes()).hexdigest()
    with (
        torch.inference_mode(),
        metalport.enable("mps", root=src, placement=mode) as ctx,
    ):
        m, _ = prior.prior.upstream()
        m.attn_impl = "absorb"
        cfg, base, _, _ = prior.full(m)
        controls = []
        for i in range(20):
            prompt = torch.randint(
                0,
                256,
                (1 + i // 10, 1 + i % 10),
                generator=torch.Generator().manual_seed(234000 + i),
            )
            ref, ids = sequence(base, prompt)
            controls.append((prompt, ref, ids))
        with torch.inference_mode(False):
            prior.open_group(rank, path, 120)
        try:
            with staged_gloo():
                data["rejections"] = prior.verify_rejections(rank)
                for i in range(200):
                    x = torch.arange(1 + i, dtype=torch.float32, device="mps") % 17
                    x = x.to((torch.float32, torch.float16, torch.bfloat16)[i % 3])
                    local = x + rank
                    if i % 2 == 0:
                        dist.all_reduce(local)
                        assert torch.equal(local, 2 * x + 1)
                    else:
                        out = [torch.empty_like(x) for _ in range(2)]
                        dist.all_gather(out, local)
                        assert torch.equal(out[0], x) and torch.equal(out[1], x + 1)
                    data["collectives"].append(i + 1)
                net = m.Transformer(cfg).eval().float()
                read = rank_reader(net, base.state_dict().__getitem__, rank, 2)
                net.load_state_dict({k: read(k) for k in net.state_dict()}, strict=True)
                net.to("mps")
                assert m.world_size == 2 and m.rank == rank
                data["parameters"] = sum(p.numel() for p in base.parameters())
                data["local"] = sum(p.numel() for p in net.parameters())
                for prompt, gold, ids in controls:
                    y, pred = sequence(net, prompt.to("mps"))
                    err = prior.relative(y, gold)
                    assert torch.equal(ids, pred)
                    data["prompts"].append(
                        dict(
                            shape=list(prompt.shape),
                            ids=pred.tolist(),
                            relative_error=err,
                        )
                    )
                data["calls"] = dict(ctx.counts)
        finally:
            dist.destroy_process_group()
    (dest / f"rank-{rank}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


def loss_worker(rank, folder, mode, dest):
    # Keep outputs separate from the historical validation files.
    failures.ROOT = dest
    failures.worker(rank, folder, mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--mode", default="source", choices=["source", "dynamic"])
    args = parser.parse_args()
    if (
        not __debug__
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or os.environ.get("GLOO_SOCKET_IFNAME") != "lo0"
    ):
        parser.error("Enable assertions, select loopback and disable fallback")
    args.dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(worker, args=(str(Path(d) / "store"), args.dest, args.mode), nprocs=2)
    with tempfile.TemporaryDirectory() as d:
        prefix = Path(d)
        out = prefix / "outputs/round120"
        out.mkdir(parents=True)
        mp.spawn(loss_worker, args=(d, args.mode, prefix), nprocs=3)
        for rank in (0, 2):
            (args.dest / f"loss-{rank}.json").write_bytes(
                (out / f"drop-{args.mode}-{rank}.json").read_bytes()
            )
    print("20 prompt batches, 200 collectives and peer loss passed")
