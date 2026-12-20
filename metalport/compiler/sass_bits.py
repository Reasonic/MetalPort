"""Prove dead preserved bytes in half-word register updates."""

from collections import deque
import re


def unused_upper_half(start, reg, edges, reads, writes, lines, beginnings, ends):
    """Follow the unknown high 16 bits through physical and temporary words.

    PRMT d, x, 0x7610, d leaves the top two bytes of d alone. Compilers
    sometimes use it to initialize a 16-bit counter in an otherwise dead
    register. All uses of those two bytes must either be overwritten or
    masked before they can influence a result, address or branch.
    """
    last_use = {
        name: i
        for i, line in enumerate(lines)
        for name in re.findall(r"%r[0-9]+", line)
    }
    pending = deque((pc, reg) for pc in edges[start])
    seen = set()
    while pending:
        pc, r = pending.popleft()
        if (pc, r) in seen:
            continue
        if len(seen) >= 4096:
            return False
        seen.add((pc, r))
        affected = {r}
        if r in reads[pc]:
            if reads[pc][r] != "word" or pc not in beginnings or pc not in ends:
                return False
            dirty = {f"%r{r}"}
            used = False
            for line in lines[beginnings[pc] : ends[pc]]:
                if dirty.isdisjoint(re.findall(r"%r[0-9]+", line)):
                    continue
                match = re.fullmatch(r"([a-z0-9.]+) (%r[0-9]+), ([%a-z0-9, ]+);", line)
                if not match:
                    return False
                op, dst, inputs = match.groups()
                args = inputs.split(", ")
                tainted = not dirty.isdisjoint(args)
                used |= tainted
                if tainted:
                    if op == "and.b32" and any(
                        x.isdecimal() and int(x) < 65536 for x in args
                    ):
                        tainted = False
                    elif op == "prmt.b32" and args[-1] == "30224":
                        tainted = args[1] in dirty
                    elif op not in (
                        "not.b32",
                        "mov.u32",
                        "add.u32",
                        "sub.u32",
                        "and.b32",
                        "or.b32",
                        "xor.b32",
                    ):
                        return False
                if tainted:
                    dirty.add(dst)
                else:
                    dirty.discard(dst)
            if not used:
                return False
            # A generated temporary saved for a later instruction would
            # escape this proof. Track only physical word registers.
            if any(
                name != f"%r{r}"
                and int(name[2:]) not in writes[pc]
                and last_use[name] >= ends[pc]
                for name in dirty
            ):
                return False
            affected = {int(name[2:]) for name in dirty if int(name[2:]) in writes[pc]}
            if r not in writes[pc]:
                affected.add(r)
        elif r in writes[pc]:
            continue
        pending.extend((target, key) for target in edges[pc] for key in affected)
    return True
