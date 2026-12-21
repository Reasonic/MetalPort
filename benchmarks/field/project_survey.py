"""Inspect pinned upstream source trees, never running arbitrary build scripts."""

from pathlib import Path
import argparse, hashlib, json, re, subprocess
from metalport.compiler.project import resolve_project, declaration
from metalport.compiler.frontend import cuda
from metalport.runtime import Unsupported

PROJECTS = [
    (
        "rusty1s/pytorch_spline_conv",
        "b2360d5f271490c75f30e633e7da654fe6be0071",
        "csrc/cuda/basis_cuda.cu",
        "torch_spline_conv._basis_cuda",
        "spline_basis_fw_kernel",
    ),
    (
        "rusty1s/pytorch_cluster",
        "e9a855c284b45edcbf0282cf70ac09bee0ce4e49",
        "csrc/cuda/radius_cuda.cu",
        "torch_cluster._radius_cuda",
        "radius_kernel",
    ),
    (
        "teddykoker/torchsort",
        "dda8a1675580fa218c91ef21d68a8066fe528ed5",
        "torchsort/isotonic_cuda.cu",
        "torchsort.isotonic_cuda",
        "isotonic_l2_kernel",
    ),
]


def outcome(fn):
    try:
        result = fn()
    except Unsupported as exc:
        return str(exc)[:300]
    return "unrecognized" if result is None else "accepted"


def survey(root):
    for repo, commit, name, public, entry in PROJECTS:
        project = root / repo.split("/")[-1]
        src = project / name

        def git(*args):
            return subprocess.check_output(["git", "-C", str(project), *args])

        assert git("rev-parse", "HEAD").decode().strip() == commit
        assert git("show", commit + ":" + name) == src.read_bytes()
        text = src.read_text()
        calls = []
        for launch in re.finditer(r"<<<[\s\S]*?>>>\s*\([\s\S]*?\);", text):
            calls.append(
                dict(line=text.count("\n", 0, launch.start()) + 1, arguments=launch[0])
            )
        assert calls
        yield dict(
            repo=repo,
            commit=commit,
            file=name,
            sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
            entry=entry,
            launches=calls,
            loader=outcome(lambda: declaration(project / "setup.py", public)),
            project=outcome(lambda: resolve_project([src], {})),
            device=outcome(lambda: cuda(text, entry)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    args.dest.write_text(json.dumps(list(survey(args.root)), indent=2))
