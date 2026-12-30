"""Write the joined shader of build_t_muse_apart and run t_muse_apart.mm on it.

usage: python -m validation.gguf.t_muse_apart METAL_SRC FOLDER compile|check|rate
METAL_SRC is ggml/src/ggml-metal of the pinned source. compile starts no GPU work, the others do.
"""
import subprocess
import sys
from pathlib import Path

from . import build_t_muse_apart as builds
from .build_prefill_v2 import MATMUL
from .t_muse_kernel import join


def main(src, out, what):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = builds.patch_sources({name: (src / name).read_text() for name in builds.HASHES}, "museApart")
    (out / "apart.metal").write_text(join(MATMUL, files, src, {MATMUL}))
    subprocess.run(["clang++", "-std=c++17", "-O2", "-fobjc-arc", Path(__file__).with_suffix(".mm"), "-framework", "Foundation",
                    "-framework", "Metal", "-o", out / "t_muse_apart"], check=True)
    return subprocess.run([out / "t_muse_apart", out / "apart.metal", what], text=True, capture_output=True)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[3] not in ("compile", "check", "rate"):
        raise SystemExit(__doc__)
    done = main(*sys.argv[1:])
    print(done.stdout + done.stderr, end="")
    raise SystemExit(done.returncode)
