"""Check real graph dispatch and retained scores on repeated, fresh requests."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

from metalport.gguf import backend
from metalport.gguf.benchmark import digest
from metalport.gguf.engine import Engine, WORKER
from .compare_joint import check_pair


def check_trace(calls, *, retain_first=False, cap=128 << 20):
    """Check the counter sequence in log order, including the memory budget."""
    total = 0
    retained = 0
    for line in calls:
        if line.startswith("MP_DEMAND "):
            _, added, live = line.split()
            total += int(added)
            if int(added) < 0 or total != int(live) or total > cap:
                raise ValueError("Inconsistent on-demand weight accounting")
        elif line.startswith("MP_RETAIN "):
            kept = int(line.split()[1])
            if not retain_first or not 1 <= kept <= 4:
                raise ValueError("Unexpected retained draft row")
            retained += 1
    if retain_first and not retained:
        raise ValueError("Retention was requested but the plugin never used it")


def audit(model, root, prompts, count, *, mtp=False, retain_first=False):
    popen = subprocess.Popen

    def trace(*args, **kwargs):
        kwargs["env"]["MP_TRACE_VERIFY"] = "1"
        return popen(*args, **kwargs)

    options = dict(predictor="lookup", depth=3)
    if mtp:
        options.update(
            predictor="mtp",
            plugin="qwen4-mtp",
            draft_rows=65536,
            replay=True,
            retain_first=retain_first,
        )
    rows = []
    with (
        patch("subprocess.Popen", trace),
        Engine(model, backend=root, context=8192, **options) as worker,
    ):
        for ids in prompts:
            r = worker.generate_ids(ids, max_tokens=count, stop_eos=False, audit=True)
            rows.append(
                dict(
                    input_sha256=digest(r["input_ids"]),
                    tokens_sha256=digest(r["tokens"]),
                    output_sha256=hashlib.sha256(r["text"].encode()).hexdigest(),
                    scores_sha256=r["scores_sha256"],
                    stats=r["stats"],
                )
            )
        fd = worker._log.fileno()
        lines = (
            os.pread(fd, os.fstat(fd).st_size, 0).decode(errors="replace").splitlines()
        )
        metal = (root / "packed" / "libggml-metal.1.dylib").read_bytes()
        cap = (768 if b"MP_SYNTHETIC_Q5" in metal else 128) << 20
        check_trace(lines, retain_first=retain_first, cap=cap)
        calls = Counter(
            line
            for line in lines
            if line.startswith(
                (
                    "MP_PANEL5 ",
                    "MP_MIXED ",
                    "MP_DEMAND ",
                    "MP_TWIN ",
                    "MP_RETAIN ",
                    "MPPLAN ",
                    "MPSHARE ",
                )
            )
        )
        prep = [line.split()[1:] for line in lines if line.startswith("MP_PACK ")]
        if prep and not 0 <= int(prep[0][1]) <= 128 << 20:
            raise ValueError("Invalid load-time weight accounting")
        if len(prep) > 1:
            raise ValueError("Multiple preparation records")
        return dict(
            manifest=json.loads((root / "packed" / (WORKER + ".json")).read_text()),
            rows=rows,
            dispatch=calls,
            prepare=dict(
                tensors=int(prep[0][0]), bytes=int(prep[0][1]), ms=float(prep[0][2])
            )
            if prep
            else None,
        )


def compare(model, roots, *, fixture=None, count=32, retain_first=False):
    if not roots or len(roots) < 2 or (retain_first and not fixture):
        raise ValueError(
            "Need a control and candidate, and an MTP fixture for retention"
        )
    if fixture:
        n, _, *ids = map(int, (fixture / "ids.txt").read_text().split())
        if n < 4096 or n > len(ids):
            raise ValueError("Use a long Qwen4 prompt")
        prompts = [ids[:4096], ids[:1024], ids[:512]]
    else:
        prompts = [list(range(1000, 1256)) * 4, list(range(120, 312)) * 3]
    rows = {}
    for i, (name, root) in enumerate(roots.items()):
        result = audit(
            model,
            root,
            prompts,
            count,
            mtp=fixture is not None,
            retain_first=retain_first and i > 0,
        )
        if i:
            for a, b in zip(
                next(iter(rows.values()))["rows"], result["rows"], strict=True
            ):
                check_pair(a, b)
        rows[name] = result
    return dict(model_sha256=backend.model_hashes(model), runs=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--root", action="append", required=True, type=Path)
    p.add_argument("--fixture", type=Path)
    p.add_argument("--retain-first", action="store_true")
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists() or len(set(r.name for r in a.root)) != len(a.root):
        p.error("Choose a fresh output and distinct build names")
    report = compare(
        a.model,
        {r.name: r for r in a.root},
        fixture=a.fixture,
        retain_first=a.retain_first,
        count=a.count,
    )
    with a.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
