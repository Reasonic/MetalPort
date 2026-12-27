"""Keep builds usable on Macs without a GPU matrix unit (M1 to M4) and on older macOS.

ggml compiles every shader file on every Mac. One kernel that names the matrix unit API outside
GGML_METAL_HAS_TENSOR stops the whole backend on M1 to M4, so builders pass their shaders through here.
"""

import os
import re

DEPLOYMENT = "13.3"  # same minimum as the official b13044 release
GUARD = "GGML_METAL_HAS_TENSOR"
API = re.compile(r"\bmpp::|\bdextents\b|\btensor_inline\b|\bexecution_simdgroups\b")
DECLARED = re.compile(r"\bvoid\s+(\w+)\s*\(|\bstruct\s+(\w+)|\btypedef\b.*\b(\w+)\s*;|\busing\s+(\w+)\s*=")


def environment():
    """Compile for the oldest supported macOS unless the caller chose another."""
    return {"MACOSX_DEPLOYMENT_TARGET": DEPLOYMENT, **os.environ}


def _code(line, inside):
    """The line without comments, and whether a block comment stays open."""
    out, i = "", 0
    while i < len(line):
        if inside:
            end = line.find("*/", i)
            if end < 0:
                return out, True
            i, inside = end + 2, False
        elif line.startswith("//", i):
            break
        elif line.startswith("/*", i):
            i, inside = i + 2, True
        else:
            out += line[i]
            i += 1
    return out, inside


def _blocks(source):
    """Top-level declarations as (first line, end line, code), outside any matrix unit guard."""
    stack, start, text, depth, inside = [], None, [], 0, False
    for i, line in enumerate(source.splitlines()):
        code, inside = _code(line, inside)
        s = code.strip()
        if s.startswith("#"):
            if re.match(r"#\s*if", s):
                stack.append(GUARD in s and "!" not in s and "ifndef" not in s)
            elif re.match(r"#\s*endif", s) and stack:
                stack.pop()
            if start is None:
                continue
        elif not s and start is None:
            continue
        if any(stack):
            continue
        if start is None:
            start, text, depth = i, [], 0
        text.append(code)
        if not s.startswith("#"):
            depth += code.count("{") + code.count("(") - code.count("}") - code.count(")")
            if depth <= 0 and s.endswith(("}", ";")):
                yield start, i + 1, "\n".join(text)
                start = None
    # Branches of an #if can leave braces open. That is fine unless the unit is involved.
    if start is not None and API.search("\n".join(text)):
        raise ValueError("Unfinished shader declaration")


def _needs(source):
    """Blocks that use the matrix unit, directly or through another such block."""
    blocks, names, found = list(_blocks(source)), set(), {}
    while True:
        before = len(found)
        for start, end, code in blocks:
            if start in found or not (API.search(code) or names & set(re.findall(r"\w+", code))):
                continue
            found[start] = end
            # Only names given at the top level of the block, not its local ones.
            for line in code.splitlines():
                if line[:1] not in ("", " ", "\t", "}"):
                    names |= {n for m in DECLARED.findall(line) for n in m if n}
        if len(found) == before:
            return found


def unguarded(source):
    """First lines of declarations that would break Macs without a matrix unit."""
    lines = source.splitlines()
    return [lines[start] for start in sorted(_needs(source))]


def guard(source):
    """Put such declarations behind the guard. Returns safe sources unchanged."""
    found = _needs(source)
    if not found:
        return source
    out = []
    for i, line in enumerate(source.splitlines()):
        if i in found.values():
            out.append("#endif")
        if i in found:
            out.append(f"#ifdef {GUARD}")
        out.append(line)
    if len(out) and len(source.splitlines()) in found.values():
        out.append("#endif")
    return "\n".join(out) + "\n"


def guard_all(sources):
    """Every Metal file of a build. Headers are included into other files and must not need the unit."""
    result = {k: guard(v) if k.endswith(".metal") else v for k, v in sources.items()}
    for name, text in result.items():
        if name.endswith((".metal", ".h")) and name.startswith("kernels/") and unguarded(text):
            raise ValueError(f"{name} needs the matrix unit on every Mac")
    return result
