"""Execute genuine Triton exports on MPS and verify complete outputs."""

import hashlib
import json
from pathlib import Path
import sys
import os
import torch
from metalport.compiler.session import TritonKernel
from metalport.runtime import Unsupported
from metalport.benchmark import runtime_info


def check(export):
    op = TritonKernel(export)
    dtype = {
        "*bf16": torch.bfloat16,
        "*fp16": torch.float16,
        "*i32": torch.int32,
        "*i64": torch.int64,
        "*fp32": torch.float32,
    }[export["args"][0][1]]
    lengths = (
        [1, 127, 128, 129, 509] if export["name"] == "move_tail" else [128, 256, 1024]
    )
    for n in lengths:
        src = torch.arange(n).mul(319).remainder(997).sub(500)
        if dtype == torch.int64:
            src = src * (1 << 38) + src.flip(0)
        src = src.to(dtype)
        dst = torch.zeros(n, dtype=dtype, device="mps")
        args = [src.to("mps"), dst]
        ref = src
        if export["name"] == "move_tail":
            args.append(n)
        else:
            ref = src.reshape(-1, 2).flip(1).flatten()
        op[((n + 127) // 128,)](*args, BLOCK=128)
        torch.testing.assert_close(dst.cpu(), ref, atol=0, rtol=0)
    return lengths


@torch.inference_mode()
def main():
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise ValueError("Disable fallback")
    digest = hashlib.sha256(
        Path(__file__).with_name("move.py").read_bytes()
    ).hexdigest()
    cases = []
    for entry in json.loads(Path(sys.argv[1]).read_text()):
        if entry["digest"] != digest:
            raise ValueError("Stale export")
        item = dict(name=entry["name"], kind=entry["args"][0][1])
        try:
            item["exact_lengths"] = check(entry)
        except Unsupported as exc:
            item["unsupported"] = str(exc)[:120]
        cases.append(item)
        print(item)
    Path(sys.argv[2]).write_text(
        json.dumps(
            dict(runtime=runtime_info(torch), source_sha256=digest, cases=cases),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
