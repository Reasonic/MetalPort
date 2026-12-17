"""Reconstruct reviewed fixtures from the original hash-locked datasets."""

import ast
import json
import sys
from pathlib import Path

from benchmarks.compatibility.fetch import CACHE, KB, book, check, download, literal

HERE = Path(__file__).resolve().parent
DATA = Path(".cache/frontier")
CUDA = "bd5f6cc46a480a279a875a20baac7f0b3773d53e993aae20726d57117ce2dfee"
TRITON = "1d695a51e86dda3620997d5bc201126d676b5c2303226715de7847991d6fbd70"


def deepseek(fetch=False):
    revision = "9b4e9788e4a3a731f7567338ed15d3ec549ce03b"
    root = Path(".cache/round21") / ("DeepSeek-V3-" + revision) / "inference"
    for path, sha in {
        "model.py": "fdb7995bc234badbf0011b5af8cf391be94343abc51305428cb9a04452116f02",
        "kernel.py": "ffee39fb93658b6ddd783c0932b1445cc4a007a061c0de2a40ac2a3b1563cc00",
        "configs/config_671B.json": "d21d797509598ffaa7c22686abdf3a94e38f31a6193dc158fffe0a6fb6ef5010",
    }.items():
        if fetch:
            download(
                f"https://raw.githubusercontent.com/deepseek-ai/DeepSeek-V3/{revision}/inference/{path}",
                root / path,
                sha,
            )
        else:
            check((root / path).read_bytes(), sha)
    return root.resolve()


def locked(name, digest):
    return json.loads(check((HERE / name).read_bytes(), digest))


def kernels():
    for c in locked("cuda.json", CUDA):
        model, p = c["key"].rsplit("_", 1)
        data = download(
            f"{KB}/{model}/problem_{p}/sample_0/kernel.json",
            CACHE / "kb" / (c["key"] + ".json"),
            c["file"],
        )
        tree = ast.parse(json.loads(data)["kernel"])
        env = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
                try:
                    env[n.targets[0].id] = literal(n.value, env)
                except (TypeError, KeyError, ValueError):
                    pass
        node = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and ast.unparse(n.func).endswith("load_inline")
        )
        kwargs = {k.arg: k.value for k in node.keywords}
        item = dict(
            src=literal(kwargs.pop("cuda_sources"), env),
            cpp=literal(kwargs.pop("cpp_sources"), env),
        )
        try:
            # A generated module label has no effect on the bindings.
            # Retain every build flag and require literal export names.
            if isinstance(kwargs.get("name"), ast.JoinedStr):
                label = kwargs["name"]
                if all(
                    isinstance(x, ast.Constant)
                    or (
                        isinstance(x, ast.FormattedValue)
                        and isinstance(x.value, ast.Name)
                        and x.format_spec is None
                        and x.conversion == -1
                    )
                    for x in label.values
                ):
                    kwargs["name"] = ast.Constant("probe_" + c["digest"][:16])
            item["options"] = {k: literal(v, env) for k, v in kwargs.items()}
        except (ValueError, TypeError, KeyError):
            item["options"] = None
        check(item["src"], c["digest"])
        check(item["cpp"], c["declaration"])
        yield dict(**c, **item)


def triton():
    for row, meta in zip(
        json.loads((DATA / "U02.json").read_bytes()),
        locked("triton.json", TRITON),
        strict=True,
    ):
        yield dict(**meta, src=check(row["src"], meta["digest"]))


if __name__ == "__main__":
    from benchmarks.compatibility.export import export_locked

    deepseek(fetch="--cached" not in sys.argv)
    DATA.mkdir(exist_ok=True, parents=True)
    if "--cached" not in sys.argv:
        list(kernels())
        (DATA / "U02.json").write_text(json.dumps(book(locked("triton.json", TRITON))))
    (DATA / "U02.json").write_text(json.dumps(list(triton())))
    export_locked(DATA, 200)
