"""Request three recurrent rollback slots for single-model validation on b13044."""

import argparse
from pathlib import Path
import shutil
import subprocess

from .build_moe import replace_once
from metalport.gguf.backend import check_binary, sha


def build(src, packed, out):
    check_binary(packed, stock=False)
    if any(out.resolve().is_relative_to(p.resolve()) for p in (src, packed)):
        raise ValueError("Use a new separate output directory")
    out.mkdir(parents=True)
    root = out / "source"
    shutil.copytree(src, root, ignore=shutil.ignore_patterns(".git", "build"))
    f = root / "common/common.cpp"
    if sha(f) != "7be4759f7687b19a0fa30aef45e6dc1528fb31d6961160046562c1af1ad5cb06":
        raise ValueError("Expected b13044 common.cpp")
    f.write_text(
        replace_once(f.read_text(), "params.speculative.need_n_rs_seq();", "3;")
    )
    build_dir = out / "build"
    subprocess.run(
        [
            "cmake",
            "-S",
            root,
            "-B",
            build_dir,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_METAL=ON",
            "-DBUILD_SHARED_LIBS=ON",
            "-DCMAKE_SKIP_BUILD_RPATH=ON",
            "-DLLAMA_BUILD_COMMON=ON",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_UI=OFF",
            "-DLLAMA_BUILD_WEBUI=OFF",
            "-DLLAMA_OPENSSL=OFF",
        ],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", build_dir, "--target", "llama-common", "-j", "7"],
        check=True,
    )
    library = "libllama-common.1.1.1.dylib"
    for name in ("packed", "parallel"):
        check_binary(packed.parent / name, stock=False)
        copy_backend(packed.parent / name, out / name, build_dir, library)


def copy_backend(packed, dest, build_dir, library):
    shutil.copytree(packed, dest, symlinks=True, ignore=shutil.ignore_patterns(library))
    shutil.copy2(build_dir / "bin" / library, dest / library)
    print(dest.name, sha(dest / library))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("src", "packed", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    build(a.src, a.packed, a.out)
