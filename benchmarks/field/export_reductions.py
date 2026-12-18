"""Compile only locked reduction sources using the network-disabled Triton exporter."""

import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path


def worker():
    import runpy

    from triton_export import export

    outputs = []
    for i, item in enumerate(json.loads(Path("requests.json").read_text())):
        path = Path(f"kernel_{i}.py")
        path.write_text(item["source"])
        try:
            op = runpy.run_path(str(path))[item["name"]]
            constants = item["constants"]
            args = (
                ["*fp32"] * (len(op.arg_names) - 2 - len(constants))
                + ["i32", "i32"]
                + ["constexpr"] * len(constants)
            )
            if item["indexed"]:
                args[0] = "*i32"
            outputs.append(export(op, args, constants, num_warps=item["warps"]))
        except Exception as exc:
            outputs.append(dict(error=str(exc)[-380:]))
    print(json.dumps(outputs))


def build(block, warps, suite, rblock):
    from benchmarks.compatibility.export import CACHE as folder
    from benchmarks.compatibility.export import IMAGE, SHA
    from benchmarks.compatibility.fetch import check
    from benchmarks.field.reductions import (
        CACHE,
        HELPERS,
        INDEXED,
        PRELUDE,
        export_name,
        references,
        validate,
    )

    if not __debug__:
        raise ValueError("Assertions required")
    dest = export_name(suite, block, warps, rblock)
    constants = {"XBLOCK": block}
    if suite == "loops":
        constants["RBLOCK"] = rblock
    items = []
    for s, r in zip(
        json.loads((CACHE / (suite + ".json")).read_bytes()),
        references(suite),
        strict=True,
    ):
        src = check(PRELUDE + s["src"], r["digest"])
        validate(s["src"])
        items.append(
            dict(
                source=src,
                name=r["name"],
                constants=constants,
                warps=warps,
                indexed=r["digest"] == INDEXED,
            )
        )
    (wheel,) = folder.glob("triton-3.5.1-*.whl")
    data = check(wheel.read_bytes(), SHA)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for f in (Path(__file__), Path("metalport/compiler/triton_export.py")):
            archive.add(f, arcname=f.name)
        for name, content in (
            (wheel.name, data),
            ("requests.json", json.dumps(items).encode()),
            ("triton_helpers.py", HELPERS.encode()),
        ):
            header = tarfile.TarInfo(name)
            header.size = len(content)
            archive.addfile(header, io.BytesIO(content))
    output = subprocess.check_output(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--pull",
            "never",
            "--platform",
            "linux/amd64",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--memory=4g",
            "--pids-limit=128",
            "-i",
            IMAGE,
            "sh",
            "-ec",
            "cd /tmp; tar --no-same-owner -xf -; python -m pip install --no-index --no-deps --no-cache-dir -q *.whl >&2; python export_reductions.py worker",
        ],
        input=buf.getvalue(),
        timeout=1000,
    )
    rows = json.loads(output)
    assert len(rows) == len(items)
    dest.write_bytes(output)
    print(sum("llvm" in x for x in rows), "Triton exports")


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        worker()
    else:
        import argparse

        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--block", default=1, type=int, choices=(1, 4, 8, 16))
        p.add_argument("--warps", default=1, type=int, choices=(1, 2, 4, 8, 16, 32))
        p.add_argument(
            "--suite",
            default="reductions",
            choices=("loops", "reductions", "reserve-reductions"),
        )
        p.add_argument("--rblock", default=128, type=int)
        a = p.parse_args()
        build(a.block, a.warps, a.suite, a.rblock)
