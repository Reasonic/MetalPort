"""Pin new pointwise CUDA workloads by source before testing MetalPort."""

import ast
import re
import json
import hashlib
import collections
from pathlib import Path
from benchmarks.compatibility.fetch import BOOK_SHA, BOOK, download

D = Path(".cache/rtx/fresh")
HERE = Path(__file__).parent


def sha(x):
    return hashlib.sha256(x.encode() if isinstance(x, str) else x).hexdigest()


def norm(src):
    fn = ast.parse(src).body[0]
    raw = "\n".join(map(ast.unparse, fn.body))
    raw = re.sub(r", eviction_policy='[^']*'", "", raw)
    return raw


def collect():
    import pyarrow.parquet as pq

    path = Path(".cache/conformance/book.parquet")
    download(BOOK, path, BOOK_SHA)
    prev = json.loads(Path("benchmarks/compatibility/lock.json").read_text())[
        "U02"
    ] + json.loads(Path("benchmarks/frontier/triton.json").read_text())
    old = {(r["uid"], r["name"]) for r in prev}
    rows = {}
    banned = set()
    count = 0
    for batch in pq.ParquetFile(path).iter_batches(
        128,
        columns=[
            "repo_name",
            "module_name",
            "uuid",
            "original_triton_code",
            "synthetic",
            "sha",
        ],
    ):
        for row in batch.to_pylist():
            if row["synthetic"]:
                continue
            for frag in row["original_triton_code"].split("async_compile.triton(")[1:]:
                fm = re.search(
                    r"(?m)^@triton\.jit\ndef (triton_poi_\w+)\(([^)]*)\):\n(?:    [^\n]*\n)+",
                    frag,
                )
                sig = re.search(r"'signature': (\{[^}]*\})", frag)
                if not fm or not sig:
                    continue
                name, args = fm.groups()
                src = fm[0]
                try:
                    raw = norm(src)
                except (SyntaxError, ValueError):
                    continue
                if (row["uuid"], name) in old:
                    banned.add(sha(raw))
                if len(src) > 6000 or not re.fullmatch(
                    r"(?:(?:in_out|in|out)_ptr\d+, ){1,12}xnumel, XBLOCK : tl.constexpr",
                    args,
                ):
                    continue
                types = list(ast.literal_eval(sig[1]).values())
                if types != ["*fp32"] * (args.count(",") - 1) + ["i32"]:
                    continue
                m = re.match(r"xnumel = (\d+)\n", raw)
                if not m or not 1 <= int(m[1]) <= 262144:
                    continue
                count += 1
                rows.setdefault(
                    sha(raw),
                    dict(
                        uid=row["uuid"],
                        repo=row["repo_name"],
                        module=row["module_name"],
                        commit=row["sha"],
                        name=name,
                        n=int(m[1]),
                        src=src,
                    ),
                )
    print("prior", len(old), len(banned), "fp32", count, len(rows))
    return [dict(**r, body=h) for h, r in rows.items() if h not in banned]


def structure(src):
    return sha(re.sub(r"\b[\d.]+\b", "#", norm(src)))


def select(pool):
    from .program import execute

    seen = set(json.loads((HERE / "excluded.json").read_bytes()))
    result = []
    order = collections.Counter()
    for r in sorted(pool, key=lambda v: sha("v1." + v["body"])):
        if r["n"] > 65536:
            continue
        if re.search(
            r"tl[.](?:full|int|broadcast|device|atomic)|libdevice.(?!r?sqrt)|tl_math.(?!exp|abs)",
            r["src"],
        ):
            continue
        pattern = structure(r["src"])
        if pattern in seen:
            continue
        try:
            r["sizes"] = execute(r)
            execute(r, 8127, (0.375, 1.125))
        except (ValueError, TypeError, ZeroDivisionError, OverflowError):
            continue
        seen.add(pattern)
        r["pattern"] = pattern
        r["digest"] = sha(r["src"])
        result.append((order[r["repo"]], len(result), r))
        order[r["repo"]] += 1
    print("eligible", len(result))
    panel = [r for _, _, r in sorted(result)]
    assert len(panel) == 1168
    freeze(panel[:1000], "lock", D)
    freeze(panel[1000:], "holdout", D / "holdout")


def freeze(selected, name, directory):
    frozen = [{k: v for k, v in r.items() if k != "src"} for r in selected]
    dest = HERE / (name + ".json")
    raw = json.dumps(frozen, indent=1) + "\n"
    if dest.exists():
        assert dest.read_text() == raw
    else:
        dest.write_text(raw)
    print("lock", sha(raw), "repos", len({r["repo"] for r in selected}))
    directory.mkdir(exist_ok=True, parents=True)
    (directory / "panel.json").write_text(json.dumps(selected))


if __name__ == "__main__":
    select(collect())
