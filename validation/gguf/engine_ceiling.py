"""Synthetic verifier bound and forced rejection checks. Never installs a worker."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from metalport.gguf import backend, engine
from metalport.gguf.benchmark import digest


def compile_diagnostic(source, root, exe):
    lib = (root / "packed").resolve()
    backend.check_binary(lib, stock=False)
    for name, expected in engine.HEADERS.items():
        if backend.sha(source / name) != expected:
            raise ValueError("Expected pinned headers")
    subprocess.run(
        [
            "clang++",
            "-O3",
            "-std=c++17",
            "-Wno-deprecated-declarations",
            "-DMP_ENGINE_DIAGNOSTICS",
            *[
                f"-I{source / p}"
                for p in (
                    "include",
                    "common",
                    "vendor",
                    "vendor/sheredom",
                    "ggml/include",
                )
            ],
            Path(engine.__file__).with_suffix(".cpp"),
            "-L",
            lib,
            "-lllama-common",
            "-lllama",
            "-lggml",
            "-lggml-base",
            "-lggml-cpu",
            f"-Wl,-rpath,{lib}",
            "-o",
            exe,
        ],
        check=True,
    )


def probe(exe, model, ids, count, context):
    if count < 10 or not ids or len(ids) + count > context:
        raise ValueError("Need a nonempty input and room for all outputs")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "MP_"))}
    with subprocess.Popen(
        [exe, model, str(context), "7", "none"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    ) as proc:
        caps = json.loads(proc.stdout.readline())
        if caps.get("max_depth") != 7:
            raise ValueError("Rollback depth unavailable")

        def run(width, ref=None, at=0, audit=True):
            request = dict(
                ids=ids,
                max_tokens=count,
                predictor="direct" if ref is None else "lookup",
                stop_eos=False,
                audit=audit,
                depth=width - 1,
                reject_at=at,
            )
            if ref is not None:
                request["reference"] = ref["tokens"]
            print(json.dumps(request), file=proc.stdin, flush=True)
            result = json.loads(proc.stdout.readline())
            if len(result.get("tokens", [])) != count:
                raise ValueError("Incomplete diagnostic")
            if ref is None:
                return result
            if result["tokens"] != ref["tokens"] or result["text"] != ref["text"]:
                raise ValueError(f"Changed answer at width {width}, rejection {at}")
            if audit and result["scores_sha256"] != ref["scores_sha256"]:
                raise ValueError(f"Changed scores at width {width}, rejection {at}")
            stats = result["stats"]
            if (
                stats["rejections"] != int(bool(at))
                or str(width) not in stats["widths"]
            ):
                raise ValueError("Did not execute requested verification")
            return dict(
                width=width,
                reject_at=at,
                scores_sha256=result.get("scores_sha256"),
                stats=stats,
            )

        ref = run(1)
        trials = []
        for width in (4, 6, 8):
            trials.extend((run(width, ref), run(width, ref, audit=False)))
        trials.extend(run(8, ref, at) for at in range(1, 8))
        proc.stdin.close()
        if proc.wait():
            raise ValueError("Diagnostic failed")
        return dict(
            capabilities=caps,
            context=context,
            tokens=count,
            input_sha256=digest(ids),
            output_sha256=digest(ref["tokens"]),
            direct_scores_sha256=ref["scores_sha256"],
            synthetic=trials,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "backend", "model", "file", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--tokens", type=int, default=64)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    ids, _, _ = backend._complete(
        args.model,
        args.backend,
        "stock",
        args.file.read_text(),
        args.context,
        args.tokens,
    )
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "diagnostic"
        compile_diagnostic(args.source, args.backend, exe)
        report = probe(exe, args.model, ids, args.tokens, args.context)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
