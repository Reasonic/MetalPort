"""Build isolated b13044 Metal routing experiments on macOS."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess

from . import portable


VARIANTS = ("stock", "hist", "scan", "local", "scan-local", "half", "half-local")
LIBRARY = "libggml-metal.1.2.0.dylib"
HASHES = {
    "kernels/mul_mm.metal": "1c16e5cc44e03b92b05bb5c9668c8857a537d49d5ee289f3f76e9b46c6849e1a",
    "kernels/mul_mm_tensor.metal": "5451a7e4f828f7fc4c7081cec396babe92192fdf580612efa6fdb2f9fb2d3000",
    "ggml-metal-ops.cpp": "e904dea7c10472127f3be8cefca5301a6e2a62410bfb48d00c8da7de6d2118c8",
}


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected source near {old}")
    return source.replace(old, new)


def route_source(mode):
    width = 16 if mode.startswith("half") else 64 if mode == "wide" else 32
    return (
        f"#define MP_TILE {width}\n"
        f"#define MP_PARALLEL {int(mode.startswith('scan'))}\n"
        + Path(__file__).with_name("route.metal").read_text()
        + "\n#undef MP_TILE\n#undef MP_PARALLEL\n"
    )


def patch_sources(original, mode):
    if mode not in VARIANTS:
        raise ValueError(mode)
    sources = original.copy()
    if mode == "stock":
        return sources
    key = "kernels/mul_mm.metal"
    src = sources[key]
    start = src.index("{", src.index("kernel void kernel_mul_mm_id_map0(")) + 1
    stop = src.index("\n}", start)
    sources[key] = src[:start] + "\n" + route_source(mode) + src[stop:]
    host = "ggml-metal-ops.cpp"
    if mode.startswith("half"):
        # Use the same upper bound for allocation and dispatch, at 16 rows.
        sources[host] = replace_once(
            sources[host], "(n_rows + 31)/32", "(n_rows + 15)/16"
        )
    if mode.endswith("local"):
        for shader in (key, "kernels/mul_mm_tensor.metal"):
            sources[shader] = replace_once(
                sources[shader],
                "const int tile = tgpig.x;",
                "const int tile = tgpig.y;",
            )
            sources[shader] = replace_once(
                sources[shader],
                "const int r0   = tgpig.y*NR0;",
                "const int r0   = tgpig.x*NR0;",
            )
        sources[host] = replace_once(
            sources[host],
            "max_tiles, (ne01 + 63)/64, 1, 128",
            "(ne01 + 63)/64, max_tiles, 1, 128",
        )
    return sources


def build_variants(variants, hashes, patch):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "release", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    build(parser.parse_args(), variants, hashes, patch)


def build(args, variants, hashes, patch):
    out = args.out.resolve()
    if out.is_relative_to(args.source.resolve()) or out.is_relative_to(
        args.release.resolve()
    ):
        raise ValueError("Use a separate build directory")
    out.mkdir(parents=True, exist_ok=False)
    root = out / "source"
    shutil.copytree(args.source, root, ignore=shutil.ignore_patterns(".git", "build"))
    metal = root / "ggml/src/ggml-metal"
    original = {}
    for file, sha in hashes.items():
        data = (metal / file).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"Need the b13044 version of {file}")
        original[file] = data.decode()
    build = out / "build"
    subprocess.run(
        [
            "cmake",
            "-S",
            root,
            "-B",
            build,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_METAL=ON",
            "-DGGML_METAL_EMBED_LIBRARY=ON",
            "-DGGML_NATIVE=ON",
            "-DBUILD_SHARED_LIBS=ON",
            "-DCMAKE_SKIP_BUILD_RPATH=ON",
            "-DGGML_CCACHE=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_UI=OFF",
            "-DLLAMA_BUILD_WEBUI=OFF",
            "-DLLAMA_OPENSSL=OFF",
        ],
        check=True,
        env=portable.environment(),
    )
    for mode in variants:
        for file, contents in portable.guard_all(patch(original, mode)).items():
            target = metal / file
            if target.read_text() != contents:
                target.write_text(contents)
        subprocess.run(
            ["cmake", "--build", build, "--target", "ggml-metal", "-j", "6"],
            check=True,
            env=portable.environment(),
        )
        binary = out / mode
        shutil.copytree(
            args.release,
            binary,
            symlinks=True,
            ignore=lambda _, names: [
                n
                for n in names
                if n == LIBRARY or (n != "llama-server" and not n.endswith(".dylib"))
            ],
        )
        shutil.copy2(build / "bin" / LIBRARY, binary / LIBRARY)
        print(
            mode,
            hashlib.sha256((binary / LIBRARY).read_bytes()).hexdigest(),
            flush=True,
        )


def main():
    build_variants(VARIANTS, HASHES, patch_sources)


if __name__ == "__main__":
    main()
