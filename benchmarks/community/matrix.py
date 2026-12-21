"""Show validated Mac configurations from local --validate-hardware reports."""

import argparse
from pathlib import Path
import re

if __package__:
    from . import compare
else:
    import compare


def matrix(reports):
    # Product names label evidence only. The runtime never consults these rows.
    pending = {f"Apple M{i}" for i in range(1, 5)}
    rows = []
    for report in reports:
        compare.quick(report)
        hw, sw = report["hardware"], report["software"]
        name = hw["chip"]
        compare.require(
            re.fullmatch(r"Apple M[1-9][0-9]*(?: Pro| Max| Ultra)?", name),
            "Expected an Apple M-series report",
        )
        compare.require(
            type(hw["gpu_cores"]) is int and hw["gpu_cores"] > 0,
            "Missing GPU core count",
        )
        compare.require(
            re.fullmatch(r"[0-9.]+", sw["os_version"]), "Expected macOS version"
        )
        compare.require(
            report.get("autotune") is True and len(report.get("decode", [])) == 3,
            "Use benchmark --validate-hardware with automatic tuning enabled",
        )
        checks = report["validation"]
        reference = compare.read(compare.EVIDENCE / "community/hardware/m5.json")
        compare.require(
            checks.keys() == reference["validation"].keys(), "Incomplete device checks"
        )
        passed = sum(v == "pass" for v in checks.values())
        skipped = sum(v.startswith("skipped") for v in checks.values())
        rows.append(
            (
                name,
                str(hw["gpu_cores"]),
                sw["os_version"],
                sw["torch"],
                f"{passed}/{len(checks)}",
                str(skipped),
                str(len(checks) - passed - skipped),
            )
        )
        pending.discard(name)
    rows.extend((name, "—", "—", "—", "Pending", "—", "—") for name in pending)
    return "\n".join(
        [
            "| Mac | GPU cores | macOS | PyTorch | Passed | Skipped | Rejected or unavailable |",
            "| --- | ---: | --- | --- | ---: | ---: | ---: |",
            *("| " + " | ".join(row) + " |" for row in sorted(rows)),
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        print(matrix(map(compare.read, args.reports)))
    except (OSError, AttributeError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
