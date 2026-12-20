"""Reproduce the archived Gaussian mismatches and verify the matching erf mode."""

import os

import torch

from .gradients import check
from .verify_atomic_replay import dual, gaussian, read


def main():
    if (
        not __debug__
        or not torch.backends.mps.is_available()
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"
    ):
        raise SystemExit("Requires MPS, assertions and no implicit fallback")
    gaussian()
    torch.set_num_threads(1)
    version = torch.__version__.split("+")[0]
    prior = {b["software"]["torch"]: b["erf_controls"] for b in dual("wheel")}
    if version not in prior:
        raise SystemExit(f"Use a reference PyTorch build from {sorted(prior)}")
    controls = {(r["seed"], r["reference"]): r for r in prior[version]}
    for record in read("gaussian"):
        if record["metadata"]["software"]["torch"] != version:
            continue
        for case in record["failures"]:
            seed = case["seed"]
            cfg = case["config"]
            double = cfg.get("precise_gaussian", False)
            row = controls.pop((seed, "double" if double else "arm"))
            assert cfg["erf_mode"] == ("torch_arm" if double else "precise")
            assert row["matched"] == ("precise" if double else "torch_arm")
            try:
                check(cfg, seed, True)
            except AssertionError as exc:
                assert exc.args[0][0] == row["original_failure"], (seed, exc)
            else:
                raise AssertionError(f"Negative control changed at seed {seed}")
            check(dict(cfg, erf_mode=row["matched"]), seed, True)
    assert not controls and len(prior[version]) == 36
    print(f"PyTorch {version} reproduced and resolved 36/36 Gaussian controls")


if __name__ == "__main__":
    main()
