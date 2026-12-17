"""Freeze the pre-existing GitHub discovery pool without consulting compiler results."""

import json
import re
from pathlib import Path

from benchmarks.compatibility.fetch import CACHE, digest, extract


def freeze(candidates, previous):
    def key(c):
        return digest("u04b-v1/" + c["url"] + "#" + str(c["line"]) + "/" + c["name"])

    def normalize(c):
        s = re.sub(r"//[^\n]*|/\*.*?\*/", "", c["body"], flags=re.S)
        return digest(re.sub(r"\s+", "", s.replace(c["name"] + "(", "entry(")))

    seen = {normalize(c) for c in previous}
    excluded = {c["repo"].lower() for c in previous}
    count = {}
    pool = []
    for c in sorted(candidates, key=key):
        repo = c["repo"].lower()
        if (
            repo in excluded
            or "*" not in c["sig"]
            or "threadIdx" not in c["body"]
            or re.search(
                r"demo|example|test|probe|hello|tutorial|bench|sanity|check|sample",
                c["path"],
                re.I,
            )
            or "double" in c["sig"]
            or normalize(c) in seen
        ):
            continue
        seen.add(normalize(c))
        pool.append((count.get(repo, 0), key(c), c))
        count[repo] = count.get(repo, 0) + 1
    rows = []
    for rank, _, c in sorted(pool)[:200]:
        data = (CACHE / "cp" / (c["key"] + ".txt")).read_bytes()
        assert any(
            x["line"] == c["line"] and x["src"] == c["src"] for x in extract(data, True)
        )
        rows.append(
            dict(
                **{k: c[k] for k in ("repo", "name", "url", "line", "key")},
                file=digest(data),
                digest=digest(c["src"]),
            )
        )
    assert len(rows) == 200
    return rows


if __name__ == "__main__":
    read = lambda f: json.loads((CACHE / f).read_text())
    rows = freeze(read("cp-candidates.json"), read("raw.json"))
    path = Path(__file__).with_name("kernels.json")
    path.write_text(json.dumps(rows, indent=2) + "\n")
    print(
        len(rows),
        len({x["repo"] for x in rows}),
        len({x["digest"] for x in rows}),
        digest(path.read_bytes()),
    )
