"""Reconstruct the discovery pool from the pinned file list and prior body hashes."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmarks.compatibility.fetch import check, digest, download
from benchmarks.field.corpus import CACHE, ROOT, cases, clean, definitions, profile
from benchmarks.field.freeze import freeze

FILES = "2c417a9071e982a5522909648a720a6fff1f715570339664351f8ea60af46bae"


def files():
    for ref, entries in json.loads(
        check((ROOT / "files.json").read_bytes(), FILES)
    ).items():
        repo, rev = ref.split("@")
        for name, (blob, sha) in entries.items():
            yield (
                repo,
                name,
                blob,
                sha,
                f"https://raw.githubusercontent.com/{repo}/{rev}/{name}",
            )


def pool(selection, fetch=False):
    sources = list(files())
    assert len(sources) == selection["file_count"] == 904
    if fetch:

        def get(item):
            _, _, blob, sha, url = item
            download(url, CACHE / "blobs" / blob, sha)

        with ThreadPoolExecutor(5) as threads:
            for _ in threads.map(get, {s[2]: s for s in sources}.values()):
                pass
    seen = set(selection["exclusions"])
    for repo, name, blob, sha, url in sources:
        data = check((CACHE / "blobs" / blob).read_bytes(), sha)
        if re.search(
            r"(^|/)(3rdparty|contrib/moderngpu|thirdparty|benchmark|docs|samples)/",
            name,
            re.I,
        ):
            continue
        try:
            text = data.decode()
        except UnicodeDecodeError:
            continue
        for match, fragment, types in definitions(text):
            body = digest(re.sub(r"\s+", "", clean(fragment).split("{", 1)[-1]))
            if body in seen:
                continue
            seen.add(body)
            yield dict(
                repo=repo,
                name=match["name"],
                url=url,
                blob=blob,
                file=sha,
                line=text.count("\n", 0, match.start()) + 1,
                start=match.start(),
                end=match.start() + len(fragment),
                types=types,
                body=body,
                digest=digest(fragment),
                program=digest(profile(repo, fragment)),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--nvrtc", type=Path)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    selection = json.loads(Path("evidence/field/selection.json").read_bytes())
    candidates = list(pool(selection, a.fetch))
    assert len(candidates) == selection["pool_count"]
    frozen = check(json.dumps(candidates), selection["pool_sha256"])
    (CACHE / "pool.json").write_text(frozen)
    print(len(candidates), "unique candidates after excluding prior bodies")
    if a.nvrtc:
        raw = a.nvrtc.read_bytes()
        report = json.loads(raw)
        assert not report["executed"] and report["nvrtc"] == "12.6.77"
        assert freeze(candidates, report["rows"]) == (cases(), cases(True))
        print(
            "Both panels match. Discovery log byte match:",
            digest(raw) == selection["discovery_sha256"],
        )


if __name__ == "__main__":
    main()
