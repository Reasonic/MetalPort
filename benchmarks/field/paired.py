"""Compare paired attention runs and diagnose score cutoffs entirely on CPU."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch


def switches(cfg, seed):
    b, h, g, m, n, d, v = [cfg[k] for k in ("b", "h", "g", "m", "n", "d", "dv")]
    gen = torch.Generator().manual_seed(seed)

    def noise(*sizes):
        return torch.randn(*sizes, generator=gen)

    q, k, _ = [
        noise(*shape).to(getattr(torch, cfg["dtype"])).float()
        for shape in ((b, h, m, d), (b, g, n, d), (b, g, n, v))
    ]
    kt = k.repeat_interleave(h // g, 1).transpose(-2, -1)
    scale = torch.tensor(d**-0.5, dtype=torch.float32).item()
    eager = (q @ kt) * scale
    precise = (q.double() @ kt.double()) * scale
    visible = torch.ones(m, n, dtype=torch.bool)
    if cfg["bias"] == "bool":
        visible = noise(m, n) > 0.2
    elif cfg["bias"] != "none":
        bias = noise(
            *{"matrix": (m, n), "padding": (b, 1, 1, n), "head": (1, h, 1, n)}[
                cfg["bias"]
            ]
        )
        eager = eager + bias
        precise = precise + bias
    precise = precise.float()
    if cfg["causal"]:
        visible &= torch.arange(n) <= torch.arange(m).view(-1, 1) + n - m

    def active(s):
        if cfg["mode"] == "rectify":
            return s > 0
        lo, hi = {"exponential": (-2.0, 2.0), "saturate": (-1.25, 1.75)}[cfg["mode"]]
        return (s >= lo) & (s <= hi)

    indices = ((active(eager) != active(precise)) & visible).nonzero()
    info = dict(changed=len(indices))
    if len(indices):
        index = tuple(indices[0])
        info.update(
            index=indices[0].tolist(),
            eager=float(eager[index]),
            precise=float(precise[index]),
        )
    return info


def compare(files):
    reports = []
    expected = None
    for file in files:
        meta = json.loads(file.with_suffix(".meta.json").read_bytes())
        assert meta["implicit_fallback"] is False
        modes = Counter()
        failures = []
        config_digest = sha256()
        lines = 0
        for n, line in enumerate(file.open()):
            row = json.loads(line)
            assert row["seed"] == meta["seed"] + n
            if n >= 41142:
                assert "failure" not in row
                continue
            cfg = row["config"]
            modes[cfg["mode"]] += 1
            config_digest.update(json.dumps(cfg, sort_keys=True).encode())
            if "failure" in row:
                f = dict(seed=row["seed"], mode=cfg["mode"], error=row["failure"][:200])
                if not meta.get("precise_scores", False):
                    f.update(switches(cfg, row["seed"]))
                failures.append(f)
            lines += 1
        assert (
            lines == 41142
            and meta["failed"] == len(failures)
            and n + 1 == meta["samples"]
        )
        assert meta["seed"] == 1351000
        h = config_digest.hexdigest()
        if expected is not None:
            assert h == expected
        expected = h
        print(file, len(failures), sum(row.get("changed", 0) > 0 for row in failures))
        reports.append(
            dict(
                run=meta, hash=sha256(file.read_bytes()).hexdigest(), failures=failures
            )
        )
    return dict(paired=lines, configs_hash=expected, modes=modes, runs=reports)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("inputs", nargs=4, type=Path, metavar="TRACE")
    a = p.parse_args()
    torch.set_num_threads(1)
    a.output.write_text(json.dumps(compare(a.inputs), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
