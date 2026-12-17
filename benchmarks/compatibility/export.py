"""Export the locked KernelBook JIT functions in a networkless Linux container."""

from pathlib import Path
import io
import json
import subprocess
import tarfile
import sys

CACHE = Path(".cache/conformance")
IMAGE = "python@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1"
SHA = "61413522a48add32302353fdbaaf92daaaab06f6b5e3229940d21b5207f47579"


def batch():
    import runpy
    from triton_export import export

    results = []
    for i, item in enumerate(json.loads(Path("U02.json").read_bytes())):
        path = Path(f"kernel_{i}.py")
        path.write_text("import triton\nimport triton.language as tl\n" + item["src"])
        try:
            op = runpy.run_path(str(path))[item["name"]]
            args = ["*fp32"] * (item["inputs"] + 1) + ["i32", "constexpr"]
            results.append(export(op, args, {"XBLOCK": 128}, num_warps=4))
        except Exception as exc:
            results.append(dict(error=str(exc)[:400]))
    print(json.dumps(results))


def build():
    from fetch import check, LOCK, LOCK_SHA

    for row, ref in zip(
        json.loads((CACHE / "U02.json").read_bytes()),
        json.loads(check(LOCK.read_bytes(), LOCK_SHA))["U02"],
        strict=True,
    ):
        check(row["src"], ref["digest"])
        if row["name"] != ref["name"]:
            raise ValueError("Entry mismatch")
    export_locked(CACHE,100)


def export_locked(folder,count):
    if __package__:
        from .fetch import check
    else:
        from fetch import check
    (wheel,) = CACHE.glob("triton-3.5.1-*.whl")
    check(wheel.read_bytes(), SHA)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for f in (
            wheel,
            Path(__file__),
            folder / "U02.json",
            Path("metalport/compiler/triton_export.py"),
        ):
            archive.add(f, arcname=f.name)
    command = (
        "cd /tmp; tar --no-same-owner -xf -; "
        "python -m pip install --no-index --no-deps --no-cache-dir -q *.whl >&2; "
        "python export.py worker"
    )
    data = subprocess.check_output(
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
            command,
        ],
        input=buf.getvalue(),
        timeout=700,
    )
    exports = json.loads(data)
    if len(exports) != count:
        raise ValueError(f"Expected {count} exports")
    print(sum("llvm" in x for x in exports), "upstream exports")
    (folder / "exports.json").write_bytes(data)


if __name__ == "__main__":
    batch() if sys.argv[1:] == ["worker"] else build()
