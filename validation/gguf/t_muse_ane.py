"""Builds and runs t_muse_ane.mm: Muse's feed-forward products on the Neural Engine, alone and beside the GPU. No model file.

usage: python -m validation.gguf.t_muse_ane FOLDER build|tiny|check|time|rate|sync [ARM,ARM] [METAL_SRC]
build only compiles the program. tiny tests it with small products. The arms are listed in t_muse_ane.mm.
METAL_SRC (ggml/src/ggml-metal of the pinned source) makes museWide the GPU work, for chips with a matrix unit.
Without it, the GPU runs Apple's own matrix product in half precision.
"""
import subprocess
import sys
from pathlib import Path

FRAMEWORKS = "Foundation", "CoreML", "CoreVideo", "QuartzCore", "IOSurface", "Metal", "MetalPerformanceShaders"
MODES = "build", "tiny", "check", "time", "rate", "sync"
ARMS = "half4", "half8", "byte4", "byte8", "block4", "scaled4", "pieces4", "square4", "rows4", "given", "given8", "ffn4", "given8h", "given8hL", "given8L", "pieces4h", "given88", "given88L"


def main(out, what, arms=",".join(ARMS), src=None):
    unknown = set(arms.split(",")) - set(ARMS)
    if what not in MODES or unknown:
        raise SystemExit(f"unknown: {what if what not in MODES else ', '.join(sorted(unknown))}\n{__doc__}")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["clang++", "-std=c++17", "-O2", "-fobjc-arc", Path(__file__).with_name("t_muse_ane.mm"),
                    *(part for name in FRAMEWORKS for part in ("-framework", name)), "-o", out / "t_muse_ane"], check=True)
    extra = []
    if src:
        from . import build_t_muse as muse
        from .build_prefill_v2 import MATMUL
        from .t_muse_kernel import join
        src = Path(src)
        wide = muse.walk_wide(muse.patch_sources({name: (src / name).read_text() for name in muse.HASHES}, "museWide"))
        (out / "wide.metal").write_text(join(MATMUL, wide, src, {MATMUL}))
        extra = [out / "wide.metal"]
    return subprocess.run(["true"] if what == "build" else [out / "t_muse_ane", out, what, arms, *extra], text=True, capture_output=True)


if __name__ == "__main__":
    if not 3 <= len(sys.argv) <= 5:
        raise SystemExit(__doc__)
    done = main(*sys.argv[1:])
    print(done.stdout + done.stderr, end="")
    raise SystemExit(done.returncode)
