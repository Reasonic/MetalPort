"""Record draft chains, or compare a stopping rule with fixed depth three.

Changing proposal work needs its own protocol. Output IDs, text and every
retained target score must still match the direct reference. Proposal counts
are reported instead of required to match. Never mix these rows with
fixed-work trials. Run one process at a time under the machine's GPU lock.
"""
import argparse
import hashlib
import json
from pathlib import Path

from metalport.gguf import backend
from metalport.gguf.benchmark import digest
from metalport.gguf.engine import LIBS, WORKER, Engine
from .verify_blocks import validate_control

SETTINGS = dict(predictor="mtp", plugin="qwen4-mtp", draft_rows=65536, replay=True)


class GatedEngine(Engine):
    draft_floor = 0.0

    def _request(self, *args, **kwargs):
        return dict(super()._request(*args, **kwargs), draft_floor=self.draft_floor)


def measure(model, root, folder, gold, *, depth, floor=0.0):
    control = validate_control(folder)
    n, count, *ids = map(int, (folder / "ids.txt").read_text().split())
    expected, = [c for c in gold["checks"] if c["input_sha256"] == digest(ids[:n])
                 and c["tokens_sha256"] == digest(ids[n:])]
    lib = root / "packed"
    manifest = json.loads((lib / (WORKER + ".json")).read_text())
    if manifest != {k: backend.sha(lib / k) for k in (*LIBS, WORKER)}:
        raise ValueError("Changed worker")
    with GatedEngine(model, backend=root, context=control["context"], depth=depth, **SETTINGS) as engine:
        engine.draft_floor = floor
        row = engine.generate_ids(ids[:n], max_tokens=count, stop_eos=False, audit=True)
        stats = row["stats"]
        if (row["tokens"] != ids[n:] or stats["cache_n"] or stats["prompt_ends"] != expected["prompt_ends"]
                or hashlib.sha256(row["text"].encode()).hexdigest() != control["sample"]["output_sha256"]):
            raise ValueError("Answer or batch boundaries changed")
        if row["scores_sha256"] != expected["checks"]["direct"]["logits_sha256"]:
            raise ValueError("Retained target scores changed")
        if stats.get("draft_floor", 0.0) != floor and abs(stats["draft_floor"] - floor) > 1e-6:
            raise ValueError("Rebuild the worker for draft gating")
        return dict(tokens=row["tokens"], stats=stats, trace=row.get("trace"),
                    scores_sha256=row["scores_sha256"], manifest=manifest, depth=depth, floor=floor)


def pairs(model, control, candidate, folders, gold, rounds, *, depth, floor):
    """Fresh requests in alternating order. The control is fixed depth three."""
    rows = []
    for i in range(rounds):
        for j, folder in enumerate(folders if i % 2 == 0 else folders[::-1]):
            order = ["control", "gated"] if (i + folders.index(folder)) % 2 == 0 else ["gated", "control"]
            row = dict(round=i, folder=folder.name, order=order)
            for side in order:
                row[side] = measure(model, control if side == "control" else candidate, folder, gold,
                                    depth=3 if side == "control" else depth,
                                    floor=0.0 if side == "control" else floor)
                row[side].pop("tokens")
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("gold", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    gold = json.loads(args.gold.read_text())
    if backend.model_hashes(args.model) != gold["model_sha256"]:
        raise ValueError("Wrong model weights")
    row = measure(args.model, args.worker, args.folder, gold, depth=7)
    if len(row["trace"]) != len(row["tokens"]) - 1:
        raise ValueError("Incomplete trace")
    with args.output.open("x") as file:
        json.dump(row, file)


if __name__ == "__main__":
    main()
