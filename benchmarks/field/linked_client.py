"""Count builds, dispatches and numerical passes from a plain CuPy client."""

from pathlib import Path
from unittest.mock import patch
import argparse, json
import torch
import metalport
from metalport.compiler import use_compiler
from metalport.compat import transform


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--image", type=Path)
    args = p.parse_args()
    root = Path(__file__).resolve().parent / "bitops"
    with use_compiler(), metalport.enable("mps", root=root) as state:
        scope = {}
        exec(transform(root / "client.py", package_root=root)[0], scope)
        with patch.object(
            torch.mps, "compile_shader", wraps=torch.mps.compile_shader
        ) as compiler:
            checked = scope["run"](str(args.image or root / "linked.ptx"))
            assert checked == 8 == state.counts["compiler/llvm_metal"]
            assert state.counts["cupy/compile_module"] == 1 and compiler.call_count > 0
            args.out.write_text(
                json.dumps(
                    dict(
                        torch=torch.__version__,
                        builds=compiler.call_count,
                        checks=checked,
                        counts=dict(state.counts),
                    ),
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
