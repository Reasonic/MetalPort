"""Checked SM89 stride loops and branches around device calls."""

import struct
from typing import NamedTuple

from .ir import require


def side_exits(code, helpers):
    """Recognize a branch around a device CALL in a BSSY/BSYNC region.

    Only the bypass path can run on Metal. A lane entering the call arm
    must trigger a transactional trap, including when stores preceded it.
    Branch displacements are relative to the following instruction.
    """
    if not helpers:
        return set(), {}
    words = [(lo, hi & ((1 << 41) - 1)) for lo, hi in struct.iter_unpack("<QQ", code)]
    skip = set()
    checks = {}
    for pc, (word, mod) in enumerate(words):
        if word & 0xFFFFFFFF != 0x7944 or mod != 0x3C00000:
            continue
        distance = word >> 32
        require(
            not distance % 16 and (pc + 1) * 16 + distance in helpers,
            "Invalid SASS call target",
        )
        require(pc >= 3, "Invalid SASS helper block")
        for start in range(pc - 1, max(-1, pc - 32), -1):
            b, s = words[start]
            if b & 0xFF00FFFF != 0x7945 or s != 0x3800000 or (b >> 32) % 16:
                continue
            end = start + (b >> 32) // 16
            slot = (b >> 16) & 255
            if not (
                pc < end < len(words) and words[end] == (0x7941 | slot << 16, 0x3800000)
            ):
                continue
            branch = pc - 2
            if branch > start + 1 and words[branch][0] & 65535 in (0x7224, 0x7202):
                branch -= 1
            if branch <= start:
                continue
            jump, flags = words[branch]
            if (
                flags != 0x3800000
                or jump & 0xFFFFFFFF not in (0x947, 0x8947, 0x9947)
                or (jump >> 32) % 16
            ):
                continue
            resume = branch + 1 + (jump >> 32) // 16
            if not (pc < resume <= end):
                continue
            marker, tag = words[pc - 1]
            if (
                marker & 0xFF00FFFF != 0x7802
                or tag != 0xF00
                or marker >> 32 != (pc + 1) * 16
            ):
                continue
            omitted = {start, end, *range(branch + 1, resume)}
            require(
                not (omitted & (skip | checks.keys()))
                and branch not in skip
                and branch not in checks,
                "Overlapping SASS calls",
            )
            skip.update(omitted)
            checks[branch] = (jump >> 12) & 15
            break
    return skip, checks


class _Stride(NamedTuple):
    head: int
    tail: int
    axis: int
    bound: int
    compare: int
    update: int
    uniform: bool
    pred: int
    rename: int
    second_bound: int | None


def stride_loop(code, exits):
    """Recognize a single natural loop closed by a predicated backward branch.

    The body must recheck the same signed upper bound after advancing by
    blockDim.x or blockDim.x * gridDim.x. Validate the branch displacement
    before emitting any PTX. The register pass checks the remaining live-ins.
    """
    words = [(a, b & ((1 << 41) - 1)) for a, b in struct.iter_unpack("<QQ", code)]
    jumps = [
        pc
        for pc, (a, _) in enumerate(words)
        if a & 65535 in (0x8947, 0x9947, 0xA947) and a >> 63
    ]
    if not jumps:
        return None
    require(len(jumps) == 1, "Unexpected SASS branch count")
    require(len(exits) >= 2, "Missing SASS loop exit")
    tail = jumps[0]
    first = exits[0] // 16
    branch, flags = words[tail]
    distance = (branch >> 32) - (1 << 32)
    head = tail + 1 + distance // 16
    require(
        0 < first < head < tail
        and distance % 16 == 0
        and branch & 0xFFFFFFFF in (0x8947, 0x9947, 0xA947)
        and flags in (0x383FFFF, 0x83FFFF)
        and exits[1] == (tail + 1) * 16,
        "Invalid SASS loop target",
    )
    second_bound = None
    if flags == 0x83FFFF:
        require(first >= 2 and branch & 65535 == 0x8947, "Invalid paired guard")
        more, extra = words[first - 1]
        require(more & 0xFFFFFF == 0x720C and extra == 0x706670)
        second_bound = more >> 32
        check, mod = words[first - 2]
        require(more >> 24 & 255 == check >> 24 & 255)
    else:
        check, mod = words[first - 1]
    require(
        (check & 0xFFFFFF, mod) in ((0x7A0C, 0x3F06270), (0x7C0C, 0xBF06270)),
        "Expected signed SASS loop guard",
    )
    axis = (check >> 24) & 255
    which = (branch >> 12) & 7
    # A MOV before the loop can rename the induction value. Verify that
    # neither the original nor the copy is redefined before loop entry.
    rename = -1
    if head == first + 3:
        copy, ctl = words[first + 1]
        if (
            copy & 0xFF00FFFF == 0x7202
            and copy >> 32 == axis
            and ctl == 0xF00
            and words[first + 2] == (0x460000047AB9, 0xA00)
        ):
            rename = first + 1
            axis = (copy >> 16) & 255
            check = (check & ~0xFF000000) | (axis << 24)
    tests = [
        pc for pc in range(head, tail) if words[pc] == (check, mod | (which << 17))
    ]

    require(len(tests) == 1, "Missing SASS loop bound")
    if second_bound is not None:
        require(
            tests[0] + 1 < tail
            and words[tests[0] + 1] == (more, 0x3F21270)
            and all(
                (a & 65535) == 0x7986 or (a >> 16) & 255 != second_bound
                for a, b in words[first + 1 : tail]
            ),
            "Changed SASS paired bound",
        )
    updates = [
        pc
        for pc in range(head, tests[0])
        if ((words[pc][0] >> 16) & 255) == axis
        and words[pc][0] & 65535 in (0x7A24, 0x7A10)
    ]
    require(len(updates) == 1, "Expected one SASS loop step")
    return _Stride(
        head,
        tail,
        axis,
        check >> 32,
        tests[0],
        updates[0],
        check & 65535 == 0x7C0C,
        which,
        rename,
        second_bound,
    )
