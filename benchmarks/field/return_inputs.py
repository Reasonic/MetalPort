"""Measure additional naturally reached SM89 sites without forcing branches."""

import argparse
import json
from pathlib import Path
import torch
import metalport
from metalport.compiler import use_compiler
from benchmarks.compatibility.fetch import digest
from .binary import cases, PANELS
from .sm89_continuations import run
from .sm89_paths import reach


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--root", type=Path, default=Path(".cache/binary"))
    args = p.parse_args()
    base = Path("evidence/field/sm89-final")
    rows = {}
    covered = set()
    for name in ("sm89_continuations", "sm89_values"):
        for item in json.loads((base / f"{name}-2.9.1.json").read_text())["rows"]:
            if item.get("layout", "cubin") != "cubin":
                continue
            key = item["panel"], item["id"]
            rows.setdefault(key, item)
            covered.update(
                (*key, s["continuation"]) for s in item["sites"] if any(s["taken"])
            )
    assert len(covered) == 112
    seeds = [148709, 201091, 720421, 942281]
    torch.set_num_threads(1)
    allcases = [{p: cases(p, seed) for p in PANELS} for seed in seeds]
    results = []
    with use_compiler(), metalport.enable("mps") as state:
        for (panel, i), item in rows.items():
            missing = [
                (j, s["continuation"])
                for j, s in enumerate(item["sites"])
                if (panel, i, s["continuation"]) not in covered
            ]
            if not missing:
                continue
            path = args.root / panel / f"{i}.cubin"
            assert digest(path.read_bytes()) == item["sha256"]
            batch = [t for collection in allcases for t in collection[panel][i]]
            errors = run(path, state, batch)
            sites = []
            for j, pc in missing:
                hit = reach(path, j, state, batch)
                assert hit["continuation"] == pc
                sites.append(hit)
            results.append(
                dict(
                    panel=panel, id=i, sha256=item["sha256"], errors=errors, sites=sites
                )
            )
            print(panel, i, len(sites), sum(any(s["taken"]) for s in sites), flush=True)
    assert sum(len(r["sites"]) for r in results) == 147
    args.dest.write_text(
        json.dumps(
            dict(torch=torch.__version__, seeds=seeds, prior=112, rows=results),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
