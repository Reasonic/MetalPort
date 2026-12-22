"""Pack reports after both machines finish. Check the cross-host hashes first."""

import gzip
import hashlib
import json
from pathlib import Path
import sys


def bundle(root, out):
    reports = {}
    direct = {}
    for arch in (70, 72, 75, 80, 86, 87, 89):
        for layout in ["ptx"] if arch < 80 else ["ptx", "cubin", "native.fatbin"]:
            suffix = f"{arch}-{layout}"
            for name, dst in [("field", reports), ("metal", direct)]:
                stem = f"{name}-{suffix}"
                dst[stem] = json.loads((root / (stem + ".json")).read_bytes())
            if arch == 87 and layout != "ptx":
                stem = f"rejected-{suffix}"
                reports[stem] = json.loads((root / (stem + ".json")).read_bytes())
            cuda = reports["field-" + suffix]
            mac = direct["metal-" + suffix]
            assert all(
                cuda[k] == mac[k]
                for k in ("manifest", "inputs", "data", "layout", "arch")
            )
            assert len(cuda["rows"]) == 806
            assert [r[0] for r in mac["rows"]] == [r[0] for r in cuda["rows"]]
            assert (
                hashlib.sha256((root / f"delta-{suffix}.npz").read_bytes()).hexdigest()
                == mac["delta"]
            )
    out.mkdir(parents=True, exist_ok=True)
    for name, group in [("corpus", reports), ("paired", direct)]:
        raw = json.dumps(group, separators=(",", ":")).encode()
        (out / (name + ".json.gz")).write_bytes(gzip.compress(raw, mtime=0))
    errors = [r[2] for v in direct.values() for r in v["rows"]]
    print(
        "Comparisons",
        len(errors),
        "numerically equal",
        errors.count(0),
        "max abs",
        max(errors),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    bundle(Path(sys.argv[1]), Path(sys.argv[2]))
