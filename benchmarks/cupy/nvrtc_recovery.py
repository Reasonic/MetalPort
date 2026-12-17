"""Compile the two exceptional sources with offline NVRTC. No GPU execution."""

import argparse
import ctypes as C
import hashlib
import io
import json
import site
import subprocess
import sys
import tarfile
from pathlib import Path


def worker():
    nv = C.CDLL(
        str(
            next(
                Path(site.getsitepackages()[0]).glob(
                    "nvidia/cuda_nvrtc/lib/libnvrtc.so.12*"
                )
            )
        )
    )

    def check(status):
        if status:
            raise RuntimeError(f"NVRTC status {status}")

    major, minor = C.c_int(), C.c_int()
    check(nv.nvrtcVersion(C.byref(major), C.byref(minor)))
    assert (major.value, minor.value) == (12, 6)
    rows = []
    for i, name, repaired, code in json.loads(Path("cases.json").read_bytes()):
        raw = code.encode()
        for arch in (75, 89, 90):
            p = C.c_void_p()
            check(nv.nvrtcCreateProgram(C.byref(p), raw, b"kernel.cu", 0, None, None))
            try:
                options = (C.c_char_p * 2)(
                    b"--std=c++17", f"--gpu-architecture=compute_{arch}".encode()
                )
                status = nv.nvrtcCompileProgram(p, 2, options)
                row = dict(
                    id=i,
                    arch=arch,
                    repaired=repaired,
                    source=hashlib.sha256(raw).hexdigest(),
                    compiled=status == 0,
                )
                size = C.c_size_t()
                if status == 6:
                    check(nv.nvrtcGetProgramLogSize(p, C.byref(size)))
                    buf = C.create_string_buffer(size.value)
                    check(nv.nvrtcGetProgramLog(p, buf))
                    row["errors"] = [
                        x.strip()
                        for x in buf.value.decode().splitlines()
                        if "error" in x and "kernel.cu(" in x
                    ]
                else:
                    check(status)
                    check(nv.nvrtcGetPTXSize(p, C.byref(size)))
                    buf = C.create_string_buffer(size.value)
                    check(nv.nvrtcGetPTX(p, buf))
                    assert f".entry {name}(".encode() in buf.value
                    row["ptx"] = hashlib.sha256(buf.value).hexdigest()
                rows.append(row)
            finally:
                check(nv.nvrtcDestroyProgram(C.byref(p)))
    print(json.dumps(rows))


def run():
    from benchmarks.cupy.recovery import repair_sort, snapshot_solver
    from benchmarks.cupy.run import LOCK, cases, source
    from validation.round123.nvrtc import IMAGE, WHEEL

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    (wheel,) = Path(".cache/nvrtc-wheels").glob("nvidia_cuda_nvrtc_cu12-12.6.77-*.whl")
    data = wheel.read_bytes()
    if not __debug__ or hashlib.sha256(data).hexdigest() != WHEEL:
        raise ValueError("Expected verified NVRTC 12.6.77 and assertions")
    programs = []
    for i, fix in ((5, snapshot_solver), (104, repair_sort)):
        entry = cases()[i]
        raw = source(entry)
        programs.extend(
            [(i, entry["name"], False, raw), (i, entry["name"], True, fix(raw))]
        )
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as bundle:
        for name, content in (
            (wheel.name, data),
            ("worker.py", Path(__file__).read_bytes()),
            ("cases.json", json.dumps(programs).encode()),
        ):
            header = tarfile.TarInfo(name)
            header.size = len(content)
            bundle.addfile(header, io.BytesIO(content))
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
            "-i",
            IMAGE,
            "sh",
            "-ec",
            "cd /tmp; tar -xf -; python -m pip install --no-index --no-deps --no-cache-dir -q *.whl >&2; python worker.py worker",
        ],
        input=archive.getvalue(),
        timeout=180,
    )
    rows = json.loads(output)
    assert len(rows) == 12
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            dict(
                manifest=LOCK,
                image=IMAGE,
                wheel=WHEEL,
                nvrtc="12.6.77",
                executed=False,
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    for row in rows[::3]:
        print(row["id"], row["repaired"], row["compiled"], row.get("errors", [])[:2])


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        worker()
    else:
        run()
