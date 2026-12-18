"""Inspect the CuPy import decision, without importing any application modules."""

import argparse
import ast
import json
from collections import Counter
from pathlib import Path

import torch

from benchmarks.cupy.run import CACHE, LOCK, cases, check
from metalport.benchmark import runtime_info
from metalport.compat import Plan
from metalport.compiler import use_compiler
from metalport.cupy_plan import route


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    rows = []
    with use_compiler():
        for k, c in {x["key"]: x for x in cases()}.items():
            text = check((CACHE / "cp" / (k + ".txt")).read_bytes(), c["file"])
            row = dict(file=c["file"], repo=c["repo"], adapted=False)
            rows.append(row)
            try:
                tree = ast.parse(text)
            except SyntaxError:
                row["syntax_error"] = True
                continue
            names = {
                n.names[0].asname or "cupy"
                for n in ast.walk(tree)
                if isinstance(n, ast.Import)
                and len(n.names) == 1
                and n.names[0].name == "cupy"
            }
            row["uses"] = sorted(
                {
                    n.attr
                    for n in ast.walk(tree)
                    if isinstance(n, ast.Attribute)
                    and isinstance(n.value, ast.Name)
                    and n.value.id in names
                }
            )
            plan = Plan(tree, "dynamic")
            route(tree, plan)
            row["adapted"] = bool(getattr(plan, "cupy_alias", None))
    a.output.write_text(
        json.dumps(
            dict(
                software=runtime_info(torch), manifest=LOCK, executed=False, rows=rows
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        len(rows),
        sum(r["adapted"] for r in rows),
        Counter(
            t for r in rows if not r["adapted"] for t in r.get("uses", ())
        ).most_common(12),
    )


if __name__ == "__main__":
    main()
