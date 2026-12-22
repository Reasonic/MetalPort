"""Local NCCL readiness and original NVRTC diagnostics without a multi-GPU claim."""

import json
import sys
import tempfile
from pathlib import Path
import torch
import torch.distributed as dist
from cupy.cuda import compiler
from cupy_backends.cuda.libs import nvrtc

data = {
    "devices": torch.cuda.device_count(),
    "nccl": torch.cuda.nccl.version(),
    "nvrtc": nvrtc.getVersion(),
    "cases": [],
}
for idx, name, edited, code in json.loads(Path(".cache/rtx/cases.json").read_text()):
    assert not edited
    try:
        compiled, _ = compiler.compile_using_nvrtc(
            code, options=("--std=c++17",), arch="89"
        )
        assert idx == 104 and name.encode() in compiled
        data["cases"].append(dict(id=idx, compiled=True))
    except compiler.CompileException as exc:
        assert idx == 5
        errors = [
            x.split("error:")[-1].strip()
            for x in str(exc).splitlines()
            if "error:" in x
        ]
        assert errors
        data["cases"].append(dict(id=idx, compiled=False, errors=errors))
with tempfile.TemporaryDirectory() as d:
    dist.init_process_group(
        "nccl", init_method="file://" + d + "/store", rank=0, world_size=1
    )
    try:
        x = torch.arange(12, device="cuda", dtype=torch.float32)
        orig = x.clone()
        dist.broadcast(x, 0)
        dist.all_reduce(x)
        y = torch.empty_like(x)
        dist.all_gather_into_tensor(y, x)
        z = torch.empty_like(x)
        dist.reduce_scatter_tensor(z, y)
        torch.cuda.synchronize()
        assert all(torch.equal(t, orig) for t in (x, y, z))
        data["single_rank_only"] = [
            "broadcast",
            "all_reduce",
            "all_gather",
            "reduce_scatter",
        ]
    finally:
        dist.destroy_process_group()
Path(sys.argv[1]).write_text(json.dumps(data, indent=2) + "\n")
print(data)
