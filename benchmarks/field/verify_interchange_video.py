"""Check video and image replay coverage with the Python standard library."""

import argparse
import gzip
import json
import math
from pathlib import Path
import re
from .vision_models import DIGESTS, SHAPES, SEGMENTATION


def audit(records):
    if not __debug__:
        raise RuntimeError("The evidence audit requires assertions")
    graphs = {}
    software = {}
    seen = set()
    batches = samples = pixels = classifications = 0
    errors = dict(ort_eager=0.0, metal_ort=0.0, metal_eager=0.0)
    for entry in records:
        row = entry["row"]
        name = row["name"]
        version = entry["software"]["torch"]
        assert software.setdefault(version, entry["software"]) == entry["software"]
        assert entry["implicit_fallback"] is False
        assert entry["seed"] == 20584122 + list(DIGESTS).index(name)
        assert (version, name) not in seen
        seen.add((version, name))
        assert row["weights"] == DIGESTS[name]
        assert re.fullmatch("[0-9a-f]{64}", row["graph"])
        assert graphs.setdefault(name, row["graph"]) == row["graph"]
        assert tuple(row["shape"]) == SHAPES.get(name, (3, 160, 160))
        assert len(row["trials"]) == 128
        for i, trial in enumerate(row["trials"]):
            n = i % 2 + 1
            assert n == trial["batch"]
            batches += 1
            samples += n
            if name in SEGMENTATION:
                assert (
                    trial["decisions"] == n * 160 * 160
                    and trial["values"] == n * 160 * 160 * 21
                )
                pixels += trial["decisions"]
            else:
                assert trial["decisions"] == n and trial["values"] == n * (
                    400 if name in SHAPES else 1000
                )
                classifications += n
            for k in errors:
                rel, miss = trial[k]
                assert type(miss) is int and miss == 0
                assert (
                    type(rel) in (int, float) and math.isfinite(rel) and 0 <= rel < 1e-4
                )
                errors[k] = max(errors[k], rel)
    assert len(software) == 2 and seen == {(v, k) for v in software for k in DIGESTS}
    return dict(
        models=len(graphs),
        torch=sorted(software),
        batches=batches,
        samples=samples,
        pixels=pixels,
        classifications=classifications,
        max_relative=errors,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    archive = parser.parse_args().archive
    print(
        json.dumps(audit(json.loads(gzip.decompress(archive.read_bytes()))), indent=2)
    )
