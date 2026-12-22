"""Build pinned, unmodified torchsort sources on the reference machine."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from torch.utils.cpp_extension import load

root = Path(sys.argv[1])
report = json.loads(Path(sys.argv[2]).read_text())
for name, digest in report["files"].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
os.environ["MAX_JOBS"] = "1"
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"
for name, suffix in (("isotonic_cuda", "cu"), ("isotonic_cpu", "cpp")):
    mod = load(
        name,
        [str(root / "torchsort" / f"{name}.{suffix}")],
        extra_cflags=["-O1", "-g0"],
        extra_cuda_cflags=["-O1"],
        verbose=True,
    )
    shutil.copyfile(mod.__file__, root / "torchsort" / (name + ".so"))
