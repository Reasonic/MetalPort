"""Run the exact four-warp SwiGLU specializations on SM89 and native Metal."""

from contextlib import nullcontext
import gzip
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from panel import D, check, fingerprint, sha, source
from transfer import LOCK, sample, wrappers

FILE = "swiglu_triton.py"
ARCHIVE = D / "transfer-llvm.json.gz"


def launch(module, name, grid, values, n):
    import triton

    assert triton.__version__ == "3.5.1"
    assert torch.cuda.get_device_capability() == (8, 9)
    width, warps = module.calculate_settings(n)
    binary = getattr(module, name)[grid](*values, num_warps=warps)
    assert binary.metadata.global_scratch_size == 0
    args = list(binary.src.signature.items())
    assert [v for _, v in args] == ["*fp32"] * 3 + ["i32", "constexpr", "constexpr"]
    aligned = []
    for (i,), flags in binary.src.attrs.items():
        assert all(tuple(flag) == ("tt.divisibility", 16) for flag in flags)
        if flags:
            aligned.append(args[i][0])
    return dict(
        version=triton.__version__,
        name=name,
        args=args,
        constants=dict(n_cols=n, BLOCK_SIZE=width),
        warps=warps,
        shared=binary.metadata.shared,
        llvm=binary.asm["llir"],
        fusion=binary.metadata.enable_fp_fusion,
        stages=binary.metadata.num_stages,
        digest=LOCK[FILE]["sha256"],
        divisible_by_16=aligned,
    )


@torch.inference_mode()
def run(device, dest):
    cuda = device == "cuda"
    raw = source(FILE, lock=LOCK)
    if cuda:
        exports = {}
    else:
        from metalport.compiler import TritonKernel

        assert device == "mps" and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
        exports = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    rows = []
    with (
        np.load(D / "transfer.npz", allow_pickle=False) as controls,
        wrappers(raw, device) if cuda else nullcontext() as module,
    ):
        for name in LOCK[FILE]["entries"]:
            for step in range(4):
                key = name + str(step)
                _, args, expected = sample(name, step)
                assert controls[key].item() == fingerprint(args)
                n = args[0].shape[-1]
                grid = (args[0].size // n,)
                width = 1 << (n - 1).bit_length()
                data = [torch.from_numpy(x.copy()).to(device) for x in args]
                values = [*data, n, n, width]
                if cuda:
                    entry = exports[key] = launch(module, name, grid, values, n)
                else:
                    entry = exports[key]
                    assert entry["name"] == name and entry["digest"] == sha(
                        raw.encode()
                    )
                    TritonKernel(entry)[grid](*values)
                assert entry["warps"] == 4
                got = [x.cpu().numpy() for x in data]
                metrics = check(args, got, expected, controls, key, "mps")
                rows.append(
                    dict(
                        name=name,
                        step=step,
                        warps=entry["warps"],
                        width=width,
                        **metrics,
                    )
                )
                print(name, n, metrics["cuda"], flush=True)
    if cuda:
        ARCHIVE.write_bytes(gzip.compress(json.dumps(exports).encode(), mtime=0))
    report = dict(
        torch=torch.__version__,
        device=device,
        archive=sha(ARCHIVE.read_bytes()),
        rows=rows,
    )
    Path(dest).write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks must be enabled")
    run(*sys.argv[1:])
