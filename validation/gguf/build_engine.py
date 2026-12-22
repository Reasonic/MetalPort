"""Build an isolated native verification backend from pinned b13044 inputs."""

from argparse import ArgumentParser, Namespace
from pathlib import Path
import shutil
import tempfile

from metalport.gguf import backend, build_moe
from metalport.gguf.engine import build_engine, PLUGINS
from . import build_replay_prune, build_verify_teams
from .build_prefill import HOST


def patch_sources(raw, mode):
    src = build_verify_teams.patch_sources(raw, mode)
    # For short multi-output graphs use the single-query attention reduction
    # schedule. Keep the actual query count for dispatch and all bounds.
    src[HOST] = build_moe.replace_once(
        src[HOST],
        "                          ne11, ne01);",
        "                          ne11, ctx->mp_verify_width ? 1 : ne01);",
    )
    return src


def build(source, release, out, plugin="none"):
    source, release, out = map(Path.resolve, (source, release, out))
    if plugin not in PLUGINS or any(out.is_relative_to(p) for p in (source, release)):
        raise ValueError("Use a supported plugin and a separate output directory")
    backend.check_binary(release, stock=True)
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        args = Namespace(source=source, release=release, out=Path(tmp) / "metal")
        build_moe.build(
            args,
            ("q5four",),
            build_verify_teams.HASHES,
            patch_sources,
        )
        base = args.out / "q5four"
        if plugin == "qwen4-mtp":
            replay = Path(tmp) / "replay"
            build_replay_prune.build(source, base, replay)
            base = replay / "runtime"
        shutil.copytree(base, out / "packed", symlinks=True)
    shutil.copytree(
        release,
        out / "stock",
        symlinks=True,
        ignore=lambda _, names: [
            name
            for name in names
            if name != "llama-server" and not name.endswith(".dylib")
        ],
    )
    backend.check_binary(out / "stock", stock=True)
    return build_engine(source, out)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "release", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--plugin", choices=PLUGINS, default="none")
    print(build(**vars(parser.parse_args())))
