"""Recover checked pointer-table inputs from untyped SM89 word loads."""


def indirect_reads(words, edges, labels, writes):
    """Find loaded pairs used as bases of a scaled address, then dereferenced.

    Only consider an uninterrupted basic block. The retry rechecks the
    entire register graph with FP32 table types, including the carry and
    matching high half. A mixed scalar/pointer use remains invalid.
    """
    result = {}
    origins = {}
    partial = {}
    derived = {}
    for pc, (w, b) in enumerate(words):
        if pc in labels or pc and edges[pc - 1] != (pc,):
            origins.clear()
            partial.clear()
            derived.clear()
        op, dst, src, imm = w & 65535, w >> 16 & 255, w >> 24 & 255, w >> 32
        if op == 0x7981 and b in (0xC1E1900, 0xC1E9900) and src in derived:
            result.setdefault(derived[src], set()).add(pc)
        low = high = None
        if (
            op == 0x7211
            and b & ~0xEF800 == 0x78000FF
            and b >> 11 & 31 == 2
            and b >> 17 & 7 != 7
            and imm in origins
            and dst % 2 == 0
        ):
            low = (b >> 17 & 7, (dst, imm, src, origins[imm]))
        if op == 0x7211 and b & ~0x38000FF == 0xF1400:
            fact = partial.get(b >> 23 & 7)
            if fact:
                out, base, index, load = fact
                if (
                    dst == out + 1
                    and imm == base + 1
                    and src == index
                    and b & 255 == index + 1
                ):
                    high = out, load
        for r in writes[pc]:
            origins.pop(r, None)
            origins.pop(r - 1, None)
            derived.pop(r, None)
            derived.pop(r - 1, None)
            partial.pop(r - 512, None)
            partial = {
                k: v for k, v in partial.items() if r not in (v[0], v[1] + 1, v[2])
            }
        if op == 0x7981 and b in (0xC1E1B00, 0xC1E9B00):
            origins[dst] = pc
        if low and src != dst:
            partial[low[0]] = low[1]
        if high:
            derived[high[0]] = high[1]
    return result
