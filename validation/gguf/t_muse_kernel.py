"""Write the joined shaders of build_t_muse and run t_muse.mm on them.

usage: python -m validation.gguf.t_muse_kernel METAL_SRC FOLDER compile|check|rate|place|shapes
METAL_SRC is ggml/src/ggml-metal of the pinned source. compile starts no GPU work, the others do.
"""
import re
import subprocess
import sys
from pathlib import Path

from . import build_t_muse as muse
from .build_t_muse_prompt import patch_sources as long_prompt
from .build_prefill_v2 import MATMUL

ARMS = {"stock": None, "pair": "musePair", "half": "museHalf", "byte": "museByte", "wide": "museWide", "walk": "museWalk", "pairwalk": "musePairWalk", "widewalk": "museWideWalk"}


def join(name, sources, folder, seen):
    """One text with every local include written out once."""
    text = sources.get(name) or next(p for p in (folder / name, folder / "kernels" / name, folder.parent / name) if p.exists()).read_text()
    def include(match):
        inner = match[1]
        key = next((k for k in (inner, "kernels/" + inner) if k in sources), inner)
        if key in seen:
            return ""
        seen.add(key)
        return join(key, sources, folder, seen)
    return re.sub(r'^\s*#include "([^"]+)"', include, text, flags=re.M).replace("#pragma once", "")


def write(src, out):
    raw = {name: (src / name).read_text() for name in muse.HASHES}
    out.mkdir(parents=True, exist_ok=True)
    (out / "long.metal").write_text(join(MATMUL, long_prompt(dict(raw), "museLong"), src, {MATMUL}))
    for arm, mode in ARMS.items():
        files = muse.patch_sources(dict(raw), mode) if mode else dict(raw)
        (out / f"{arm}.metal").write_text(join(MATMUL, files, src, {MATMUL}))


def main(src, out, what):
    src, out = Path(src), Path(out)
    write(src, out)
    subprocess.run(["clang++", "-std=c++17", "-O2", "-fobjc-arc", Path(__file__).with_name("t_muse.mm"), "-framework", "Foundation",
                    "-framework", "Metal", "-o", out / "t_muse"], check=True)
    return subprocess.run([out / "t_muse", out, what], text=True, capture_output=True)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[3] not in ("compile", "check", "rate", "place", "shapes"):
        raise SystemExit(__doc__)
    done = main(*sys.argv[1:])
    print(done.stdout + done.stderr, end="")
    raise SystemExit(done.returncode)
