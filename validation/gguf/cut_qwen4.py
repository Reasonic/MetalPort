"""A small Qwen4 file with the real first N layers, for tests of one group of layers: python3 -m validation.gguf.cut_qwen4 MODEL OUT N

Embedding, final mix, output table and tokenizer stay. The n-gram embeddings (their table alone has 11.5 GB) and the MTP layer are left out, so the
answers are worthless, but both engines calculate the same. Only for speed and for comparing values, never for quality.
"""
import re
import struct
import sys
from pathlib import Path

SIZES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
TEXT, ARRAY, ALIGN = 8, 9, 32


def number(f, kind):
    return struct.unpack("<" + kind, f.read(struct.calcsize(kind)))[0]


def text(f):
    return f.read(number(f, "Q")).decode()


def value(f, kind):
    if kind == TEXT:
        return text(f)
    if kind == ARRAY:
        inner, count = number(f, "I"), number(f, "Q")
        return inner, [value(f, inner) for _ in range(count)]
    return number(f, SIZES[kind])


def pack_text(s):
    return struct.pack("<Q", len(s.encode())) + s.encode()


def pack(kind, v):
    if kind == TEXT:
        return pack_text(v)
    if kind == ARRAY:
        return struct.pack("<IQ", v[0], len(v[1])) + b"".join(pack(v[0], x) for x in v[1])
    return struct.pack("<" + SIZES[kind], v)


def read(f):
    """Keys as (name, kind, value), tensors as (name, shape, type, place in the file, bytes)."""
    if f.read(4) != b"GGUF" or number(f, "I") != 3:
        raise ValueError("Need a GGUF file of version 3")
    count, keys = number(f, "Q"), number(f, "Q")
    metadata = []
    for _ in range(keys):
        name = text(f)
        kind = number(f, "I")
        metadata.append((name, kind, value(f, kind)))
    if any(name == "general.alignment" for name, _, _ in metadata):
        raise ValueError("Only the usual alignment")
    found = []
    for _ in range(count):
        name = text(f)
        shape = [number(f, "Q") for _ in range(number(f, "I"))]
        found.append([name, shape, number(f, "I"), number(f, "Q")])
    start = (f.tell() + ALIGN - 1) // ALIGN * ALIGN
    f.seek(0, 2)
    ends = [t[3] for t in found[1:]] + [f.tell() - start]       # with the filling up to the next tensor
    if ends != sorted(ends):
        raise ValueError("The tensors are not in order")
    return metadata, [(n, s, t, start + o, end - o) for (n, s, t, o), end in zip(found, ends)]


def cut_keys(metadata, layers):
    kept = []
    for name, kind, v in metadata:
        short = name.split(".", 1)[1]
        if name.startswith("split.") or short.startswith("ple.") or short == "embedding_length_per_layer_input":
            continue
        if short == "block_count":
            v = layers
        elif short == "nextn_predict_layers":
            v = 0
        elif short in ("attention.recurrent_layers", "attention.compress_ratios"):
            v = (v[0], v[1][:layers])
        elif name == "general.name":
            v = f"{v}, first {layers} layers, only for tests"
        kept.append((name, kind, v))
    return kept


def wanted(name, layers):
    if name.startswith("per_layer"):
        return False
    block = re.match(r"blk\.(\d+)\.(.*)", name)
    return not block or int(block[1]) < layers and not block[2].startswith("ple_")


def main():
    source, out, layers = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    if layers % 4 or not 0 < layers <= 40:
        raise ValueError("Need whole groups of four layers")
    with source.open("rb") as f, out.open("xb") as o:
        metadata, tensors = read(f)
        metadata = cut_keys(metadata, layers)
        tensors = [t for t in tensors if wanted(t[0], layers)]
        head, at = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata)), 0
        head += b"".join(pack_text(n) + struct.pack("<I", k) + pack(k, v) for n, k, v in metadata)
        for name, shape, kind, _, size in tensors:
            at = (at + ALIGN - 1) // ALIGN * ALIGN
            head += pack_text(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", n) for n in shape) + struct.pack("<IQ", kind, at)
            at += size
        o.write(head)
        for name, _, _, place, size in tensors:
            o.write(b"\0" * (-o.tell() % ALIGN))
            f.seek(place)
            while size:
                part = f.read(min(size, 64 << 20))
                if not part:
                    raise ValueError(f"{name} is cut off")
                o.write(part)
                size -= len(part)
    print(f"{out.name}: {layers} layers, {len(tensors)} tensors, {out.stat().st_size/1e9:.2f} GB")


if __name__ == "__main__":
    main()
