"""Audit wrapping counters, staged Triton products and local-rank reports offline."""

from collections import Counter
import json
from pathlib import Path
import re

from fetch_ports import LOCK

BASE = Path("evidence/field/transfers")


def audit():
    if not __debug__:
        raise RuntimeError("Run with assertions")
    totals = Counter()
    worst = 0
    hashes = {}
    artifacts = {}
    for build, version in (("291", "2.9.1"), ("214", "2.14.0")):

        def read(name):
            record = json.loads((BASE / f"{build}-{name}.json").read_bytes())
            info = record["software"]
            assert info["torch"] == version and info["os"] == "macOS"
            sha = info["runtime_sha256"]
            assert re.fullmatch("[0-9a-f]{64}", sha)
            assert hashes.setdefault(name, sha) == sha
            return record

        counters = read("counter")
        assert counters["repeat"] == 32768 and counters["seed"] == 20330005
        assert counters["implicit_fallback"] is False
        for op in ("inc", "dec"):
            values = counters["records"][op]
            assert values == dict(
                cuda=32768,
                ptx=32768,
                cupy=32768,
                extension=65536,
                tickets=44195520,
                rollback=98304,
            )
            totals.update(values)
        tiles = read("tiles")
        assert (
            tiles["implicit_fallback"] is False
            and tiles["seed"] == 20340320
            and tiles["count"] == 4096
        )
        assert tiles["weights"] == {
            n: LOCK[n]["files"]["model.safetensors"]["digest"]
            for n in ("qwen", "qwen3", "gemma")
        }
        names = {
            f"tile-{dtype}-{dims}-{stage}"
            for dtype in ("fp16", "bf16")
            for dims in (
                "16-16-16-1",
                "16-16-32-1",
                "32-32-16-1",
                "32-32-16-4",
                "32-32-32-2",
                "64-32-32-4",
            )
            for stage in (2, 3, 4)
        }
        counts = Counter()
        for r in tiles["records"]:
            name = r["name"]
            names.remove(name)
            assert 0 < r["shared"] <= 23040
            assert r["counts"] == dict(
                qwen=1024, qwen3=1024, gemma=1024, integer=1024, rejected=4096
            )
            assert 0 <= r["max_rel_l2"] < 1e-6
            assert (
                artifacts.setdefault(name, r["artifact_sha256"]) == r["artifact_sha256"]
            )
            worst = max(worst, r["max_rel_l2"])
            counts.update(r["counts"])
        assert not names and counts == tiles["totals"]
        totals["tile_products"] += sum(
            counts[k] for k in ("qwen", "qwen3", "gemma", "integer")
        )
        totals["tile_rejections"] += counts["rejected"]
        for placement, world, count in (
            ("mps", 2, 4096),
            ("mixed", 4, 8192),
            ("roots", 4, 2048),
        ):
            record = read(placement)
            packed = placement != "roots"
            assert record["physical_gpus"] == 1 and record["coalesced"] is packed
            assert record["seed"] == 20510000 and record["count"] == count
            calls = (9 if packed else 3) * count
            invalid = 14 if packed else 8
            assert record["rows"] == [
                dict(
                    rank=j,
                    backend="gloo",
                    device="mps" if placement == "mps" or j % 2 else "cpu",
                    calls=calls,
                    rejected=invalid,
                    recovered=invalid,
                )
                for j in range(world)
            ]
            totals["collectives"] += calls
            totals["recoveries"] += invalid
        exchange = read("exchange")
        assert (
            exchange["seed"] == 20510000
            and exchange["world"] == 4
            and exchange["count"] == 2048
        )
        assert exchange["valid"] == 8193 and exchange["rejected"] == 7
        totals["exchange_suite"] += exchange["valid"]
    assert len({hashes[k] for k in ("mps", "mixed", "roots", "exchange")}) == 1
    return dict(totals=totals, max_relative_l2=worst)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
