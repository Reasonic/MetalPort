"""Build exact and fast mode from source into one backend, for M1 and later on macOS 13.3 or newer.

python -m validation.gguf.build_modes --source LLAMA_CPP_b13044 --release OFFICIAL_b13044 --out BACKEND

exact: t_exact_prompt:exactAllRelease. fast: t_decode_release:fastTileChain. Both get the same worker and the same libllama. Fast mode's extra kernels need the GPU
matrix unit of M5 and later. On older Macs they stay off, and what remains of fast mode there has not been measured.
"""
import argparse
from argparse import Namespace
from pathlib import Path
import shutil
import tempfile

from metalport.gguf import backend, build_moe, engine, modes
from . import build_replay_prune
from . import build_t_decode_release as release_build
from . import build_t_exact_prompt as exact_build

FAST = {"fastTileChain": release_build}


def build(source, release, out, fast="fastTileChain"):
    source, release, out = (Path(p).resolve() for p in (source, release, out))
    if fast not in FAST or any(out.is_relative_to(p) for p in (source, release)):
        raise ValueError("Use a known fast build and a separate output directory")
    backend.check_binary(release, stock=True)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp = Path(tmp)
        bases = {}
        for mode, module in (("exactAllRelease", exact_build), (fast, FAST[fast])):
            args = Namespace(source=source, release=release, out=tmp / ("metal-" + mode))
            build_moe.build(args, [mode], module.HASHES, module.patch_sources)
            bases[mode] = tmp / ("base-" + mode)
            bases[mode].mkdir()
            shutil.move(args.out / mode, bases[mode] / "packed")
            shutil.rmtree(args.out)
        # One libllama for both: draft updates without output. It is built on a folder with a changed Metal library.
        build_replay_prune.build(source, bases[fast] / "packed", tmp / "replay")
        made = {}
        for mode, base in bases.items():
            shutil.copy2(tmp / "replay/runtime" / build_replay_prune.LIB, base / "packed" / build_replay_prune.LIB)
            engine.build_engine(source, base)          # gives a valid manifest, then the final worker replaces it
            release_build.build_worker(source, base, tmp / mode)
            made[mode] = tmp / mode / "packed"
        modes.install(made["exactAllRelease"], made[fast], out, stock=release)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("source", "release", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--fast", choices=FAST, default="fastTileChain")
    a = p.parse_args()
    print(build(a.source, a.release, a.out, a.fast))
