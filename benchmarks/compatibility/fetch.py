"""Reconstruct the source fixtures without importing upstream packages."""

import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess

CACHE = Path(".cache/conformance")
ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "lock.json"
LOCK_SHA = "666af6547d89cc2750b9471eb1bc45ea2e1cde3b1e9229962fabafa2dc84c7ee"
BOOK = "https://huggingface.co/datasets/GPUMODE/KernelBook/resolve/b76504d85f7f14ef4b1fad81f136f638f2ce625b/dataset_permissive.parquet"
BOOK_SHA = "64af2baa3c9a835dac85a5d0c772cc698610bccd5c63c44a56ebe0afaf5d9ed2"
KB = "https://huggingface.co/datasets/ScalingIntelligence/kernelbench-samples/raw/b32b70bf2d84c7395a94a214e83183152233f298/baseline_eval/level1"


def digest(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def check(data, expected):
    if digest(data) != expected:
        raise ValueError("Source digest mismatch")
    return data


def download(url, path, sha):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        data = subprocess.check_output(
            [
                "curl",
                "--proto",
                "=https",
                "-fsSL",
                "--retry",
                "3",
                "--max-filesize",
                "95000000",
                url,
            ]
        )
        path.write_bytes(check(data, sha))
    return check(path.read_bytes(), sha)


def literal(node, env):
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return literal(node.left, env) + literal(node.right, env)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "strip"
    ):
        return literal(node.func.value, env).strip()
    return ast.literal_eval(node)


def extract(data, raw=False):
    tree = ast.parse(data.decode() if raw else json.loads(data)["kernel"])
    env = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                env[node.targets[0].id] = literal(node.value, env)
            except (KeyError, ValueError, TypeError):
                pass
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        kw = {k.arg: k.value for k in node.keywords}
        if raw and ast.unparse(node.func).endswith(".RawKernel"):
            try:
                yield dict(
                    src=literal(node.args[0] if node.args else kw["code"], env), line=node.lineno
                )
            except (KeyError, ValueError, TypeError):
                pass
        if not raw and ast.unparse(node.func).endswith("load_inline"):
            yield dict(
                src=literal(kw.pop("cuda_sources"), env),
                cpp=literal(kw.pop("cpp_sources"), env),
                options={k: literal(v, env) for k, v in kw.items()},
            )


def fixture(row):
    key = row["key"]
    raw = "recipe" in row
    if raw:
        url, path = row["url"], CACHE / "cp" / f"{key}.txt"
    else:
        model, p = key.rsplit("_", 1)
        url, path = f"{KB}/{model}/problem_{p}/sample_0/kernel.json", CACHE / "kb" / f"{key}.json"
    data = download(url, path, row["file"])
    item = next(
        x
        for x in extract(data, raw)
        if x.get("line") == row.get("line") and digest(x["src"]) == row["digest"]
    )
    if not raw:
        check(item["cpp"], row["declaration"])
        item["device"] = check(item["src"][: row["end"]], row["unit"])
    return {**row, **item}


def book(rows):
    import pyarrow.parquet as pq

    path = CACHE / "book.parquet"
    download(BOOK, path, BOOK_SHA)
    want = {(x["uid"], x["name"]): x for x in rows}
    found = {}
    for batch in pq.ParquetFile(path).iter_batches(256, columns=["uuid", "triton_code"]):
        for obj in batch.to_pylist():
            for m in re.finditer(
                r"(?ms)^@triton\.jit\ndef (triton_\w+)\([^)]*\):\n(?:    [^\n]*\n)+",
                obj["triton_code"],
            ):
                row = want.get((obj["uuid"], m[1]))
                if row and digest(m[0]) == row["digest"]:
                    found[row["digest"]] = dict(row, src=m[0])
    return [found[x["digest"]] for x in rows]


def main():
    lock = json.loads(check(LOCK.read_bytes(), LOCK_SHA))
    for suite in ("U01", "U02", "U03", "U04"):
        with ThreadPoolExecutor(6) as pool:
            rows = lock[suite]
            items = book(rows) if suite == "U02" else list(pool.map(fixture, rows))
        (CACHE / f"{suite}.json").write_text(json.dumps(items))
        print(suite, len(items))


if __name__ == "__main__":
    main()
