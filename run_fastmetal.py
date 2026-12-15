"""Start the upstream FastMetal runner with only its MLX dependencies.

Put the reviewed FastVideo sources in .cache/compare/official as documented in
RUNNERS.md. This isolates optional package-level training and multi-device
imports. No upstream inference modules or functions are replaced.
"""
from pathlib import Path
import runpy
import sys
from types import ModuleType


def main():
    root = Path(__file__).resolve().parent / ".cache/compare/official"
    for name in ("fastvideo","fastvideo.models","fastvideo.models.schedulers",
                 "fastvideo.distributed","fastvideo.platforms"):
        namespace = ModuleType(name)
        folder = root.joinpath(*name.split("."))
        namespace.__path__ = [str(folder)]
        namespace.__file__ = str(folder/"__init__.py")
        sys.modules[name] = namespace
        if "." in name:
            parent, child = name.rsplit(".",1)
            setattr(sys.modules[parent],child,namespace)
    runpy.run_path(str(root/"examples/inference/basic/mlx_wan_prompt_to_video.py"),
                   run_name="__main__")


if __name__ == "__main__":
    main()
