"""Compile independently extracted CUDA entries with offline NVRTC. No GPU execution."""

import argparse
import ctypes as C
import hashlib
import io
import json
import os
import site
import subprocess
import sys
import tarfile
from pathlib import Path

# Fixed-width names normally provided by stdint.h, matching the Clang ABI.
TYPES = """typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef short int16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;
"""


BLACKWELL = (100, 101, 120)
WHEEL_128 = "a7756528852ef889772a84c6cd89d41dfa74667e24cca16bb31f8f061e3e9994"
TARGETS = (70, 72, 75, 80, 86, 87, 89, 90, *BLACKWELL)


def compile_group(group):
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
    target = int(os.environ.get("FIELD_COMPUTE", "89"))
    assert (major.value, minor.value) == (12, 8 if target in BLACKWELL else 6)
    rows = []
    for i, name, code in group:
        raw = (TYPES + code).encode()
        for arch in (target,):
            assert arch in TARGETS
            p = C.c_void_p()
            check(nv.nvrtcCreateProgram(C.byref(p), raw, b"kernel.cu", 0, None, None))
            try:
                symbol = name.encode()
                check(nv.nvrtcAddNameExpression(p, symbol))
                options = (C.c_char_p * 2)(
                    b"--std=c++17", f"--gpu-architecture=compute_{arch}".encode()
                )
                status = nv.nvrtcCompileProgram(p, 2, options)
                row = dict(
                    id=i,
                    arch=arch,
                    entry=name,
                    program=hashlib.sha256(code.encode()).hexdigest(),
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
                    lowered = C.c_char_p()
                    check(nv.nvrtcGetLoweredName(p, symbol, C.byref(lowered)))
                    assert b".entry " + lowered.value + b"(" in buf.value
                    row["ptx"] = hashlib.sha256(buf.value).hexdigest()
                    if os.environ.get("EXPORT_PTX") == "1":
                        row["assembly"] = buf.value.decode("ascii")
                rows.append(row)
            finally:
                check(nv.nvrtcDestroyProgram(C.byref(p)))
    return rows


def worker():
    # Isolate NVRTC lifetime. A driver-free compiler process can terminate
    # while compiling an invalid translation unit. Retain every rejection.
    programs = json.loads(Path("cases.json").read_bytes())

    def chunk(group):
        result = subprocess.run(
            [sys.executable, __file__, "group"],
            input=json.dumps(group).encode(),
            stdout=subprocess.PIPE,
        )
        if result.returncode == 0:
            return json.loads(result.stdout)
        if len(group) > 1:
            mid = len(group) // 2
            return chunk(group[:mid]) + chunk(group[mid:])
        return [dict(id=group[0][0], compiled=False, status=result.returncode)]

    rows = []
    for j in range(0, len(programs), 32):
        rows += chunk(programs[j : j + 32])
    print(json.dumps(rows))


def run():
    from benchmarks.field.corpus import LOCK, RESERVE, cases, source
    from validation.round123.nvrtc import IMAGE, WHEEL

    parser = argparse.ArgumentParser(description=__doc__)
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument("--reserve", action="store_true")
    source_group.add_argument("--packed-dot", action="store_true")
    parser.add_argument("output", type=Path)
    parser.add_argument("--compute", choices=TARGETS, type=int, default=89)
    source_group.add_argument("--discovery", type=Path)
    parser.add_argument(
        "--ptx-dir", type=Path, help="Keep compiler output for the PTX replay"
    )
    args = parser.parse_args()
    path = args.output
    version, expected = (
        ("12.8.93", WHEEL_128) if args.compute in BLACKWELL else ("12.6.77", WHEEL)
    )
    (wheel,) = Path(".cache/nvrtc-wheels").glob(
        f"nvidia_cuda_nvrtc_cu12-{version}-*.whl"
    )
    data = wheel.read_bytes()
    if not __debug__ or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Expected verified NVRTC {version} and assertions")
    if args.packed_dot:
        from benchmarks.field.packed_dot import program

        programs = [(i, "packed", program(bool(i & 1), i >= 2)) for i in range(4)]
    else:
        programs = []
        pool = (
            json.loads(args.discovery.read_text())
            if args.discovery
            else cases(args.reserve)
        )
        for i, entry in enumerate(pool):
            name = entry["name"]
            if entry["types"]:
                name += "<" + ",".join(entry["types"]) + ">"
            programs.append((i, name, source(entry)))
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
            "--env",
            "EXPORT_PTX=1" if args.ptx_dir else "EXPORT_PTX=0",
            "--env",
            f"FIELD_COMPUTE={args.compute}",
            "--security-opt=no-new-privileges",
            "-i",
            IMAGE,
            "sh",
            "-ec",
            "cd /tmp; tar -xf -; python -m pip install --no-index --no-deps --no-cache-dir -q *.whl >&2; python worker.py worker",
        ],
        input=archive.getvalue(),
        timeout=1200,
    )
    rows = json.loads(output)
    assert len(rows) == len(programs)
    if args.ptx_dir:
        args.ptx_dir.mkdir(parents=True, exist_ok=False)
    for i, row in enumerate(rows):
        assembly = row.pop("assembly", None)
        if assembly is not None and args.ptx_dir:
            raw = assembly.encode("ascii")
            assert hashlib.sha256(raw).hexdigest() == row["ptx"]
            (args.ptx_dir / f"{i}.ptx").write_bytes(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            dict(
                manifest=None
                if args.discovery or args.packed_dot
                else (RESERVE if args.reserve else LOCK),
                image=IMAGE,
                wheel=expected,
                nvrtc=version,
                executed=False,
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    print(sum(r["compiled"] for r in rows), len(rows))


if __name__ == "__main__":
    if sys.argv[1:] == ["group"]:
        print(json.dumps(compile_group(json.load(sys.stdin))))
    elif sys.argv[1:] == ["worker"]:
        worker()
    else:
        run()
