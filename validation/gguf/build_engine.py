"""Build an isolated native verification backend from pinned b13044 inputs."""

from argparse import ArgumentParser, Namespace
from pathlib import Path
import shutil
import tempfile

from metalport.gguf import backend, build_moe
from metalport.gguf.engine import build_engine, PLUGINS
from . import build_replay_prune, build_verify_teams, build_short_q6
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


def short_q6_sources(raw, mode):
    return build_short_q6.apply(patch_sources(raw, mode))


def shared_sources(raw, mode):
    from .build_verify_q8 import apply

    return apply(short_q6_sources(raw, mode), "four")


def paired_sources(raw, mode):
    from .build_verify_q5 import apply

    return apply(shared_sources(raw, mode), "pair4")


def joint_sources(raw, mode):
    from .build_joint_prompt import apply

    return apply(shared_sources(raw, mode), "compact16", short=True)


VERIFICATION = {
    "q6-q8-joint": (build_short_q6.HASHES, joint_sources),
    "standard": (build_verify_teams.HASHES, patch_sources),
    "q6": (build_short_q6.HASHES, short_q6_sources),
    "q6-q8": (build_short_q6.HASHES, shared_sources),
    "q5-q6-q8": (build_short_q6.HASHES, paired_sources),
}


def build(
    source, release, out, plugin="none", *, verification="standard", gate_step=32
):
    if verification not in VERIFICATION:
        raise ValueError("Unknown verifier configuration")
    if gate_step not in (32, 128):
        raise ValueError("Choose the standard or experimental gate step")
    hashes, transform = VERIFICATION[verification]
    if gate_step == 128:
        from .build_gate_tiles import apply

        original = transform

        def transform(raw, mode):
            return apply(original(raw, mode), "k128")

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
            hashes,
            transform,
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
    parser.add_argument(
        "--verification",
        choices=tuple(VERIFICATION),
        default="standard",
        help="Choose optional Q6_K and Q8_0 reuse, Q5_K token pairs or joint expert scheduling",
    )
    parser.add_argument(
        "--gate-step",
        type=int,
        choices=(32, 128),
        default=32,
        help="Experimental K tile for eligible four-stream Q6_K prompt gates",
    )
    print(build(**vars(parser.parse_args())))
