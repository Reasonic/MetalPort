"""Group still-unobserved SM89 continuations by the translated skip predicate.

This is a local backwards slice, not a reachability proof. Never walk past
a branch or a label to guess the definition of a register.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from metalport.compiler import sass
from .sm89_continuations import layout
from .verify_close6 import load, returns


def definition(lines, before, reg):
    for i in reversed(range(before)):
        line = lines[i]
        if line.endswith(":") or "bra " in line or line.startswith("@"):
            break
        if reg not in line:
            continue
        instr = re.fullmatch(r"([\w.]+) (%\w+), (.+);", line)
        assert instr, line
        if instr[2] == reg:
            return i, instr[1], instr[3].split(", ")
    raise ValueError(f"Missing local definition for {reg} at {before}")


def classify(lines, branch):
    predicate = lines[branch].split()[0]
    pos, op, args = definition(lines, branch, predicate.lstrip("@!"))
    assert op == "mov.pred" and len(args) == 1
    pos, op, args = definition(lines, pos, args[0])
    if op != "setp.ne.u32":
        return op
    assert predicate.startswith("@!") and args.count("0") == 1
    reg = next(r for r in args if r != "0")
    while True:
        pos, op, args = definition(lines, pos, reg)
        if op != "mov.u32":
            return "nonzero/" + op
        (reg,) = args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    reached, remaining = returns("214")
    assert (reached, remaining) == returns("291")
    result = []
    for row in load("../local30/214-returns")["rows"]:
        p, i = row["panel"], row["id"]
        raw = (Path(".cache/binary") / p / f"{i}.cubin").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row["sha256"]
        ir = sass.translate(raw)
        lines = ir.splitlines()
        positions = layout(ir)
        for site in row["sites"]:
            pc = site["continuation"]
            if any(site["taken"]) or (p, i, pc) in reached:
                continue
            kind = classify(lines, positions[pc][0])
            result.append(dict(panel=p, id=i, continuation=pc, guard=kind))
    print(Counter(r["guard"] for r in result))
    args.dest.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
