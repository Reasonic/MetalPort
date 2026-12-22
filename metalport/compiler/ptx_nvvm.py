"""Decode NVPTX pointer qualifiers, launch requirements and guarded scalar memory."""

from math import prod
import re
from .ir import require

REG = r"%[A-Za-z]{1,8}[0-9]{1,4}"
ID = r"[a-zA-Z_$][a-zA-Z0-9_$]{0,511}"
ADDR = rf"\[\s*{REG}\s*(?:[+-]\s*\d{{1,9}})?\s*\]"


def required(text):
    matches = re.findall(
        r"(?m)^[ \t]*\.reqntid[ \t]+(\d{1,4}(?:[ \t]*,[ \t]*\d{1,4}){0,2})[ \t]*$", text
    )
    if not matches:
        return ()
    require(len(matches) == 1, "Duplicate required block size")
    dims = tuple(map(int, matches[0].split(",")))
    require(all(dims) and prod(dims) <= 1024 and (len(dims) < 3 or dims[2] <= 64))
    return dims + (1,) * (3 - len(dims))


def normalize(text):
    """Only discard unused constant data and cache hints with no data uses."""
    require("mp_ptx_skip_" not in text, "Reserved label")
    if required(text):
        text = re.sub(
            r"(\))\s*\.reqntid[ \t]+[0-9, \t]+\n\s*\{", r"\1\n{", text, count=1
        )
    global_bytes = rf"(?m)^[ \t]*\.global \.align 1 \.b8 ({ID})\[(\d{{1,3}})\] = \{{([0-9, ]+)\}};[ \t]*$"

    def unused(m):
        vals = m[3].split(",")
        require(
            len(re.findall(r"(?<![\w$])" + re.escape(m[1]) + r"(?![\w$])", text)) == 1
            and len(vals) <= int(m[2])
            and all(v.strip().isdigit() and int(v) < 256 for v in vals),
            "Invalid or used PTX data",
        )
        return ""

    text = re.sub(global_bytes, unused, text)
    pointers = set(
        re.findall(rf"\.param\s+\.u64\s+\.ptr\s+\.global\s+\.align\s+1\s+({ID})", text)
    )
    text = re.sub(
        r"(\.param\s+\.u64)\s+\.ptr\s+\.global\s+\.align\s+1\s+", r"\1 ", text
    )
    # NVPTX sometimes leaves the unused high word undefined. Elide a
    # round trip only when its only use is the immediately adjacent truncation.
    registers = {
        name: (int(bits), int(count))
        for bits, name, count in re.findall(
            r"\.reg\s+\.b(32|64)\s+(%[a-zA-Z]{1,8})<([0-9]{1,5})>;", text
        )
    }

    def checked(reg, width):
        name, index = re.fullmatch(r"(%[a-zA-Z]+)([0-9]+)", reg).groups()
        bits, count = registers.get(name, (0, 0))
        return bits == width and int(index) < count and str(int(index)) == index

    def low(m):
        if (
            checked(m[1], 64)
            and checked(m[3], 32)
            and len(re.findall(re.escape(m[1]) + r"(?!\w)", text)) == 2
        ):
            return f"mov.b32 {m[4]}, {m[2]};"
        return m[0]

    text = re.sub(
        rf"mov\.b64\s+({REG}),\s*\{{({REG}),\s*({REG})\}};\s*cvt\.u32\.u64\s+({REG}),\s*\1;",
        low,
        text,
    )
    lines = []
    policies = set()
    for line in text.splitlines():
        s = line.strip()
        m = re.fullmatch(rf"ld\.param\.b64\s+({REG}),\s*\[({ID})\];", s)
        if m and m[2] in pointers:
            lines.extend(
                [
                    f"ld.param.u64 {m[1]}, [{m[2]}];",
                    f"cvta.to.global.u64 {m[1]}, {m[1]};",
                ]
            )
            continue
        m = re.fullmatch(
            rf"createpolicy\.fractional\.L2::evict_(?:last|first)\.b64\s+({REG}),\s*1\.0;",
            s,
        )
        if m:
            reg = m[1]
            require(
                reg not in policies
                and len(re.findall(re.escape(reg) + r"(?!\d)", text)) == 3
                and lines
                and re.fullmatch(rf"mov\.u64\s+{reg},\s*0x0;", lines[-1].strip()),
                "Escaping cache policy",
            )
            policies.add(reg)
            continue
        m = re.fullmatch(
            rf"@(!?{REG})\s+ld\.global(\.L1::evict_(?:first|last)\.L2::cache_hint)?\.b32\s+\{{\s*({REG})\s*\}},\s*({ADDR})(?:,\s*({REG}))?;",
            s,
        )
        if m:
            require(
                bool(m[2]) == bool(m[5]) and (not m[5] or m[5] in policies),
                "Unknown cache policy",
            )
            if m[5]:
                policies.remove(m[5])
            instr = f"ld.global.u32 {m[3]}, {''.join(m[4].split())};"
        else:
            m = re.fullmatch(
                rf"@(!?{REG})\s+st\.global\.b32\s+({ADDR}),\s*\{{\s*({REG})\s*\}};", s
            )
            if m:
                instr = f"st.global.u32 {''.join(m[2].split())}, {m[3]};"
        if m:
            label = f"mp_ptx_skip_{len(lines)}"
            pred = m[1][1:] if m[1].startswith("!") else "!" + m[1]
            lines.extend([f"@{pred} bra {label};", instr, label + ":"])
            continue
        m = re.fullmatch(rf"mov\.b64\s+\{{({REG}),\s*({REG})\}},\s*({REG});", s)
        if m:
            require(m[1] != m[2])
            lines.extend(
                [f"mov.b64 {{{m[1]}, _}}, {m[3]};", f"mov.b64 {{_, {m[2]}}}, {m[3]};"]
            )
            continue
        lines.append(line)
    require(not policies, "Unused PTX cache policy")
    return "\n".join(lines)
