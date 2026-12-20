"""Audit cache layout, weight packing and paired generation records offline."""

from collections import Counter
import gzip
import json
from pathlib import Path
import re

from fetch_ports import LOCK

ROOT = Path("evidence/field/cache-layouts")


def load(name):
    data = json.loads(gzip.decompress((ROOT / (name + ".json.gz")).read_bytes()))
    assert data["implicit_fallback"] is False
    return data


def audit():
    if not __debug__:
        raise RuntimeError("Evidence verification needs assertions")
    totals = Counter()
    builds = {}
    hashes = {}
    for build, torch in (("291", "2.9.1"), ("214", "2.14.0")):
        for model in ("qwen", "qwen3", "gemma"):
            label = build + "-" + model
            project = load(label)
            generated = load("decoded-512-" + label)
            for data in (project, generated):
                assert data["software"]["torch"] == torch and data["model"] == model
                assert data["weights"] == LOCK[model]["files"]["model.safetensors"]
                assert builds.setdefault(build, data["software"]) == data["software"]
            assert (project["count"], project["seed"]) == (64, 19986001)
            cases = project["cases"]
            assert len(cases) == {"gemma": 872, "qwen": 1160, "qwen3": 1584}[model]
            assert len({(r["key"], r["bias"], r["batch"]) for r in cases}) == len(cases)
            assert all(
                r["batch"] in (1, 2, 4, 8)
                and r["cold"] == 1
                and r["warm"] == 64
                and r["packed"] + r["other"] == 64
                and 0 < r["packed"] <= 64
                for r in cases
            )
            for k in ("cold", "warm", "packed", "other"):
                n = sum(r[k] for r in cases)
                assert n == project["totals"][k]
                totals[k] += n
            rows = generated["rows"]
            assert generated["bit_exact"] and [r["prompt"] for r in rows] == list(
                range(8)
            )
            for r in rows:
                assert (
                    r["packed"] > 0
                    and r["tokens"] == 512
                    and re.fullmatch("[0-9a-f]{64}", r["sha256"])
                )
                assert r["logit_count"] == 512 * (
                    262144 if model == "gemma" else 151936
                )
                totals.update(
                    {
                        "prompts": 1,
                        "tokens": r["tokens"],
                        "logits": r["logit_count"],
                        "decode_packed": r["packed"],
                    }
                )
        replay = load("strided-" + build)
        assert replay["software"]["torch"] == torch
        assert len(replay["rows"]) == 384
        for i, r in enumerate(replay["rows"]):
            assert r["seed"] == 20050213 + i
            assert r["layout"] == ("head", "plane", "time", "channel")[i // 3 % 4]
            assert (
                r["dtype"]
                == ("torch.float32", "torch.float16", "torch.bfloat16")[i % 3]
            )
            assert r["valid"] == r["restored"] == 512 and r["views"] == 2048
        for k in ("valid", "restored", "views"):
            count = sum(r[k] for r in replay["rows"])
            assert count == replay["totals"][k]
            totals[k] += count
        for name, info in (("strided", replay["software"]), ("packing", builds[build])):
            assert (
                hashes.setdefault(name, info["runtime_sha256"])
                == info["runtime_sha256"]
            )
    return dict(totals)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
