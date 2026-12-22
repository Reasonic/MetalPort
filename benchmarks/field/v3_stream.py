"""Generate from all 61 DeepSeek-V3 or R1 layers using two local MPS ranks."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import tempfile
import time
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import metalport
from benchmarks.frontier.fetch import deepseek
from metalport.collectives import staged_gloo
from metalport.rank_stream import partition, stream_parameters

from .v3_ranges import Checkpoint, add_model, verify

DT = {"F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32, "BF16": torch.bfloat16}
ALIASES = {
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "ffn_norm",
    "mlp": "ffn",
    "self_attn": "attn",
    "q_a_proj": "wq_a",
    "q_a_layernorm": "q_norm",
    "q_b_proj": "wq_b",
    "kv_a_proj_with_mqa": "wkv_a",
    "kv_a_layernorm": "kv_norm",
    "kv_b_proj": "wkv_b",
    "o_proj": "wo",
    "gate_proj": "w1",
    "up_proj": "w3",
    "down_proj": "w2",
    "e_score_correction_bias": "bias",
    "embed_tokens": "embed",
    "lm_head": "head",
}


def name(key):
    return ".".join(
        ALIASES.get(part, part) for part in key.removeprefix("model.").split(".")
    )


class Reader:
    def __init__(self, ckpt, group, log):
        self.ckpt = ckpt
        self.paths = []
        for span in ckpt.spans(group):
            path = ckpt.fetch(span)
            self.paths.append((*span, path))
            log.add(path.name)

    def read(self, key, rows=None):
        k, a, b, shape, dtype = self.ckpt.tensors[key]
        if rows is not None:
            start, count = rows
            verify(0 <= start < start + count <= shape[0], "Bad row slice")
            stride = (b - a) // shape[0]
            a, b = a + start * stride, a + (start + count) * stride
            shape = (count, *shape[1:])
        data = bytearray(b - a)
        pos = a
        for shard, start, end, path in self.paths:
            if k != shard or end <= a or start >= b:
                continue
            lo, hi = max(start, a), min(end, b)
            verify(pos == lo, "Range gap or overlap")
            with path.open("rb") as f:
                f.seek(lo - start)
                verify(
                    f.readinto(memoryview(data)[lo - a : hi - a]) == hi - lo,
                    "Short read",
                )
            pos = hi
        verify(pos == b, "Missing tensor bytes")
        return torch.frombuffer(data, dtype=DT[dtype]).view(shape)

    def pair(self, key, local, rank, world):
        _, _, _, shape, dtype = self.ckpt.tensors[key]
        part = partition(shape, local, rank, world)
        # Contiguous ranks can skip the other rows on disk. Unaligned FP8
        # and column splits use the generic in-memory partitioner.
        rows = scale_rows = None
        if part and part[0] == 0:
            _, start, count = part
            if dtype != "F8_E4M3" or start % 128 == 0:
                rows = (start, count)
                scale_rows = (start // 128, (count + 127) // 128)
        w = self.read(key, rows)
        return w, self.read(
            key + "_scale_inv", scale_rows
        ) if w.element_size() == 1 else None


def validate_schema(params, fields, ckpt, rank, world):
    keys = {key for v in fields.values() for key in v}
    verify(
        params.keys() == keys and len(keys) == sum(map(len, fields.values())),
        "Bad checkpoint parameter mapping",
    )
    for group, bindings in fields.items():
        used = set()
        for local, key in bindings.items():
            _, _, _, shape, dtype = ckpt.tensors[key]
            partition(shape, params[local].shape, rank, world)
            used.add(key)
            if dtype == "F8_E4M3":
                scale = key + "_scale_inv"
                verify(
                    ckpt.tensors[scale][3:]
                    == ([(n + 127) // 128 for n in shape], "F32"),
                    "Wrong scale grid",
                )
                used.add(scale)
        verify(used == set(ckpt.groups[group]), "Unused checkpoint entries")


def install(model, ckpt, rank, world, stack, report, device):
    # Verify the entire local schema, even for experts that are never selected.
    fields = {}
    for group, keys in ckpt.groups.items():
        layer, expert = group
        if expert is not None and expert // (256 // world) != rank:
            continue
        fields[group] = {name(k): k for k in keys if not k.endswith("_scale_inv")}
    params = dict(model.named_parameters())
    validate_schema(params, fields, ckpt, rank, world)
    report["local_fields"] = len(params)
    reads = set()
    pool = stack.enter_context(concurrent.futures.ThreadPoolExecutor(5))
    prefixes = {m: n + "." for n, m in model.named_modules()}

    def hook(mod, group):
        weights = fields[group]
        # Do not load the norm and head twice.
        if group[0] == 61:
            weights = {
                n: k
                for n, k in weights.items()
                if n.startswith("head." if mod is model.head else "norm.")
            }
        prefix = prefixes[mod]
        local = {n.removeprefix(prefix): k for n, k in weights.items()}
        shape = {key: params[n].shape for n, key in weights.items()}
        reader = None

        def read(key):
            nonlocal reader
            if reader is None:
                reader = Reader(ckpt, group, reads)
            return reader.pair(key, shape[key], rank, world)

        stack.enter_context(
            stream_parameters(mod, local, read, rank=rank, world=world, device=device)
        )

        def after(module, args, result):
            nonlocal reader
            reader = None
            if result is not None and group[1] is None and 0 <= group[0] < 61:
                verify(torch.isfinite(result).all().item(), "Nonfinite layer")
                report["layers"].append(group[0])
                if rank == 0:
                    print(
                        "layer",
                        len(report["tokens"]),
                        group[0],
                        round(time.monotonic() - report["start"], 2),
                        flush=True,
                    )

        stack.callback(mod.register_forward_hook(after, always_call=True).remove)

    hook(model.embed, (-1, None))
    hook(model.norm, (61, None))
    hook(model.head, (61, None))

    def route(i):
        def preload(module, args, result):
            ids = result[1].cpu().tolist()
            verify(
                all(len(row) == len(set(row)) == 8 for row in ids),
                "Unexpected expert count",
            )
            owned = sorted(
                {e for row in ids for e in row if e // (256 // world) == rank}
            )
            report["routes"].append([i, ids, owned])
            spans = [s for e in owned for s in ckpt.spans((i, e))]
            list(pool.map(ckpt.fetch, spans))

        return preload

    for i, block in enumerate(model.layers):
        hook(block, (i, None))
        if i >= 3:
            stack.callback(block.ffn.gate.register_forward_hook(route(i)).remove)
            for e, expert in enumerate(block.ffn.experts):
                if expert is not None:
                    hook(expert, (i, e))
    return reads


def cache_hashes(net, pos):
    rows = []
    for block in net.layers:
        data = hashlib.sha256()
        for cache in (block.attn.kv_cache, block.attn.pe_cache):
            live = cache[:, :pos].cpu()
            verify(
                torch.isfinite(live).all() and live[:, -1].count_nonzero(),
                "Unpopulated cache",
            )
            data.update(live.view(torch.uint8).numpy().tobytes())
        rows.append(data.hexdigest())
    return rows


def worker(rank, path, args):
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.bfloat16)
    root = deepseek()
    lock = json.loads(args.lock.read_text()) if args.lock else None
    ckpt = Checkpoint(args.cache, args.download, lock=lock, model=args.model)
    report = dict(
        rank=rank,
        world=2,
        torch=torch.__version__,
        revision=ckpt.revision,
        model=args.model,
        downloads_enabled=args.download,
        locked=lock is not None,
        step_seconds=[],
        layers=[],
        tokens=[],
        routes=[],
        start=time.monotonic(),
        prompt=args.prompt,
        top=[],
    )
    dist.init_process_group(
        "gloo",
        init_method="file://" + path,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=480),
    )
    try:
        with (
            torch.inference_mode(),
            metalport.enable("mps", root=root, placement="dynamic") as ctx,
            staged_gloo(),
            ExitStack() as stack,
        ):
            sys.path.insert(0, str(root))
            import model as m

            verify(Path(m.__file__).resolve() == root / "model.py", "Unexpected source")
            cfg = m.ModelArgs(
                **json.loads((root / "configs/config_671B.json").read_bytes())
            )
            cfg.max_batch_size = 1
            # Expand the same FP8 weights to BF16 at layer entry instead of at GEMM.
            cfg.dtype = "bf16"
            with torch.device("meta"):
                net = m.Transformer(cfg).eval()
            verify(m.world_size == 2 and m.rank == rank, "Wrong tensor-parallel rank")
            net.freqs_cis = m.precompute_freqs_cis(cfg).to("mps")
            for block in net.layers:
                for key in ("kv_cache", "pe_cache"):
                    buf = getattr(block.attn, key)
                    setattr(
                        block.attn,
                        key,
                        torch.zeros(
                            (1, len(args.prompt) + args.steps, *buf.shape[2:]),
                            dtype=buf.dtype,
                            device="mps",
                        ),
                    )
            paths = install(net, ckpt, rank, 2, stack, report, "mps")
            cache_history = []
            ids = args.prompt
            pos = 0
            for turn in range(args.steps):
                start = time.monotonic()
                logits = (
                    net(torch.tensor([ids], device="mps", dtype=torch.int64), pos)
                    .float()
                    .cpu()
                )
                verify(
                    logits.shape == (1, 129280) and torch.isfinite(logits).all(),
                    "Invalid logits",
                )
                if pos:
                    verify(
                        cache_history == cache_hashes(net, pos),
                        "Earlier cache positions were changed",
                    )
                pos += len(ids)
                cache_history = cache_hashes(net, pos)
                ids = logits.argmax(1).tolist()
                report["tokens"].extend(ids)
                report["top"].append(
                    [
                        logits.topk(5).indices.tolist(),
                        logits.topk(5).values.tolist(),
                        hashlib.sha256(logits.numpy().tobytes()).hexdigest(),
                    ]
                )
                report["step_seconds"].append(time.monotonic() - start)
                print("generated", rank, turn, ids, flush=True)
                report.setdefault("cache", []).append(cache_history)
            report["prefix_preserved"] = True
            verify(all(p.is_meta for p in net.parameters()), "Leaked live parameters")
            report["ranges"] = sorted(paths)
            report["counts"] = dict(ctx.counts)
            report["seconds"] = time.monotonic() - report.pop("start")
            verify(report["layers"] == list(range(61)) * args.steps, "Skipped layers")
            (args.out / f"rank{rank}.json").write_text(
                json.dumps(report, allow_nan=False) + "\n"
            )
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    add_model(parser)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--lock",
        type=Path,
        help="Reject reads outside a pinned set of byte-range digests",
    )
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--prompt", type=int, nargs="+", default=[19923])
    args = parser.parse_args()
    verify(
        os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") == "0"
        and torch.backends.mps.is_available(),
        "Need MPS without fallback",
    )
    verify(
        1 <= args.steps <= 16
        and 1 <= len(args.prompt) <= 16
        and all(0 <= t < 129280 for t in args.prompt),
        "Invalid generation options",
    )
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(worker, args=(str(Path(d) / "group"), args), nprocs=2)


if __name__ == "__main__":
    main()
