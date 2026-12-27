"""Count reusable K/V reads in pairs of packed sparse attention rows.

Pass consecutive rows per sequence and per layer. Each input row contains the
original packed int32 slots including padding. No token data is returned.
"""
from operator import index

WIDTH = 32


def _blocks(row, keys):
    # The shader skips a whole block at -MAXHALF but still visits individual
    # -MAXHALF entries when other biases in the same group are larger.
    active, padding, previous = [], False, -1
    for entry in row:
        word = index(entry)
        if not -(1 << 31) <= word < 1 << 32:
            raise ValueError("Not a packed 32-bit entry")
        if word in (-1, 0xffffffff):
            padding = True
            continue
        bias, address = (word >> 16) & 0xffff, word & 0xffff
        if padding or not previous < address < keys or (bias & 0x7c00) == 0x7c00:
            raise ValueError("Invalid packed sparse row")
        active.append((address, bias))
        previous = address
    groups = {}
    for offset in range(0, len(active), WIDTH):
        block = active[offset:offset + WIDTH]
        if any(bias != 0xfbff for _, bias in block):
            groups[offset] = tuple(address for address, _ in block)
    return groups


def coverage(sequences, keys):
    """Upper bound on reads avoided by disjoint, adjacent query pairs."""
    keys = index(keys)
    if not 0 < keys <= 65535:
        raise ValueError("Requires a 16-bit packed key range")
    reads = saved = rows = paired = matched = 0
    for sequence in sequences:
        left = None
        for row in sequence:
            right = _blocks(row, keys)
            reads += sum(map(len, right.values()))
            rows += 1
            if left is None:
                left = right
                continue
            paired += 1
            for offset, addresses in right.items():
                if left.get(offset) == addresses:
                    saved += len(addresses)
                    matched += 1
            left = None
    return dict(rows=rows, pairs=paired, matched_groups=matched, reads=reads,
                reusable_reads=saved, fraction=saved / reads if reads else 0.0)
