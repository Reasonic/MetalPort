#!/usr/bin/env python3
"""make_small_table.py PROJECTION.npz MODEL.gguf DRAFT.gguf OUT.gguf [COLUMNS]: the draft's file with a small copy of Muse's output table.

OUT is DRAFT, byte for byte, with two more tensors behind it (metalport/gguf/core/muse_draft/small.mm reads them):
  small_asks.weight    F16  [6656, numbers]      z = asks*input
  small_table.weight   Q4_K [COLUMNS, 202048]    (output table - mean)*words in `numbers` = COLUMNS - 128 directions. The first 128 have 8 bits, as two columns
PROJECTION: `words` and `asks` [6656][numbers or more], the most important direction first, and `mean` [6656]: the mean of the table's rows.
Only numpy. About half a minute, 3 GB of memory."""
import struct, sys
import numpy as np

EIGHT, TYPES = 128, {"F16": 1, "Q4_K": 12}
NUMBER = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class File:
    """Where things lie in a GGUF file."""
    def __init__(self, path):
        self.path, f = path, open(path, "rb")
        one = lambda c: struct.unpack("<" + c, f.read(struct.calcsize("<" + c)))[0]
        text = lambda: f.read(one("Q"))
        def value(kind):
            if kind == 8: return text()
            if kind != 9: return one(NUMBER[kind])
            kind, n = one("I"), one("Q")
            if kind in NUMBER: f.seek(n*struct.calcsize(NUMBER[kind]), 1)
            else:
                for _ in range(n): value(kind)
        assert f.read(4) == b"GGUF"
        one("I"); tensors, keys, align = one("Q"), one("Q"), 32
        for _ in range(keys):
            name, kind = text(), one("I"); v = value(kind)
            if name == b"general.alignment": align = v
        self.tensors, self.align = {}, align
        for _ in range(tensors):
            name = text().decode(); ne = [one("Q") for _ in range(one("I"))]; kind = one("I"); self.tensors[name] = ne, kind, one("Q")
        self.head = f.tell()
        self.base = (self.head + align - 1)//align*align
        f.seek(0, 2); self.size = f.tell()
    def q4(self, name):
        ne, kind, at = self.tensors[name]
        assert kind == TYPES["Q4_K"], name
        return np.memmap(self.path, np.uint8, "r", self.base + at, (ne[1], ne[0]//256, 144))


def unpacked(b):            # blocks with one scale and one minimum, as Muse's are
    head = np.ascontiguousarray(b[..., :4]).view(np.float16).astype(np.float32)
    q = b[..., 16:].reshape(len(b), -1, 4, 32)
    code = np.stack([q & 15, q >> 4], 3).reshape(len(b), -1, 256).astype(np.float32)
    return (code*((b[..., 4] & 63)*head[..., 0])[..., None] - ((b[..., 8] & 63)*head[..., 1])[..., None]).reshape(len(b), -1)


def blocks(v, eight):       # [words][numbers] -> [words][144]. eight: 128 numbers with 8 bits, otherwise 256 with 4
    low, high = v.min(1, keepdims=True), v.max(1, keepdims=True)
    mid, wide, most, share = (low + high)/2, (high - low)/2, 255 if eight else 15, 17 if eight else 1       # two columns 16*z and z add up to 17*z, and the product takes minimum*sum
    best = None
    for part in (1.0,) if eight else (1.0, .85, .7):        # cutting off the largest values can lose less
        scale = np.maximum(2*wide*part/most, 1e-6).astype(np.float16)
        least = (-(mid - wide*part)/share).astype(np.float16)
        s, m = scale.astype(np.float32), -least.astype(np.float32)*share
        code = np.rint((v - m)/s).clip(0, most)
        error = ((code*s + m - v)**2).sum(1, keepdims=True)
        if best is None: best = [error, scale, least, code]
        else:
            better = error < best[0]
            best = [np.where(better, new, old) for new, old in zip((error, scale, least, code), best)]
    _, scale, least, code = best
    code = code.astype(np.uint8)
    if eight: code = np.concatenate([code >> 4, code & 15], 1)
    factor = (least[:, 0] != 0).astype(np.uint8)
    least[factor == 0] = 0
    out = np.zeros((len(v), 144), np.uint8)
    out[:, :4] = np.ascontiguousarray(np.concatenate([scale, least], 1)).view(np.uint8)
    out[:, 4:8], out[:, 8:12], out[:, 12:16] = 1, factor[:, None], (1 | factor << 4)[:, None]
    code = code.reshape(-1, 4, 2, 32)
    out[:, 16:] = (code[:, :, 0] | code[:, :, 1] << 4).reshape(-1, 128)
    return out


def main(projection, model, draft, out, columns=1280):
    columns = int(columns); numbers = columns - EIGHT
    p, d, table = np.load(projection), File(draft), File(model).q4("output.weight")
    words, asks, mean = p["words"][:, :numbers], p["asks"][:, :numbers], p["mean"]
    assert words.shape[1] == numbers and columns%256 == 0 and "small_table.weight" not in d.tensors
    with np.errstate(all="ignore"):
        small = np.concatenate([(unpacked(np.array(table[i:i + 4096])) - mean)@words for i in range(0, len(table), 4096)])
    assert np.isfinite(small).all()                         # numpy on a Mac warns about its products without a reason
    small *= 256/np.abs(small).max()                        # only the order of the scores matters
    starts = [(0, EIGHT)] + [(i, i + 256) for i in range(EIGHT, numbers, 256)]
    q = np.concatenate([blocks(small[:, a:b], a == 0)[:, None] for a, b in starts], 1)
    new = [("small_asks.weight", [asks.shape[0], numbers], "F16", asks.T.astype(np.float16).tobytes()), ("small_table.weight", [columns, len(table)], "Q4_K", q.tobytes())]
    up = lambda n: (n + d.align - 1)//d.align*d.align
    with open(draft, "rb") as f, open(out, "wb") as o:
        head = bytearray(f.read(d.head)); head[8:16] = struct.pack("<Q", len(d.tensors) + len(new))
        at = up(d.size - d.base)
        for name, ne, kind, data in new:
            head += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I2QIQ", 2, *ne, TYPES[kind], at); at = up(at + len(data))
        o.write(head); o.write(bytes(up(len(head)) - len(head)))
        f.seek(d.base)
        while piece := f.read(1 << 26): o.write(piece)
        for _, _, _, data in new: o.write(bytes(up(o.tell()) - o.tell())); o.write(data)
    # read again what was written: the draft's own bytes, and how far the small table is from what it stands for
    n = File(out)
    assert all(n.tensors[k] == v for k, v in d.tensors.items())
    with open(draft, "rb") as f, open(out, "rb") as o:
        f.seek(d.base); o.seek(n.base); left = d.size - d.base
        while left:
            size = min(left, 1 << 26); assert f.read(size) == o.read(size), "the draft's own bytes changed"; left -= size
    back = unpacked(np.array(n.q4("small_table.weight")[:4096]))
    back = np.concatenate([back[:, :EIGHT]*16 + back[:, EIGHT:2*EIGHT], back[:, 2*EIGHT:]], 1)
    error = np.linalg.norm(back - small[:4096], axis=0)/np.linalg.norm(small[:4096], axis=0)
    print(f"{out}: {columns} columns, {numbers} numbers, {q.size/1e6:.0f} + {2*asks.size/1e6:.0f} MB. Rounded by {100*error[:EIGHT].max():.2f}% at most in the first {EIGHT} numbers, by {100*np.median(error[EIGHT:]):.1f}% in half of the others")


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]) if len(sys.argv) in (5, 6) else __doc__)
