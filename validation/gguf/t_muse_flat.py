"""How exact are Muse's large products when a whole row of Q4_K weights shares one INT8 scale? CPU only, real weights and inputs.

usage: python -m validation.gguf.t_muse_flat MUSE_Q4_K.gguf INPUTS.bin [ROWS]
       python -m validation.gguf.t_muse_flat MUSE_Q4_K.gguf scan
scan reads the block headers of every Q4_K tensor and lists the rows whose blocks differ most.
INPUTS.bin comes from t_muse_inputs.cpp. ROWS weight rows of each tensor are compared (default 1024, spread evenly).

The exact result is x times the decoded weights in FP64. Each way is measured by its error for one token, as a part of the
rms of that token's exact results:
  stock     weights rounded to half, inputs as they are (the rounding of the sums is not included)
  half      weights and inputs in half
  wide      inputs in INT8 with a scale for every 256 columns, weights as they are
  row 8 bits   weights in INT8 with one scale for a row, inputs in half
  row 4 bits, one scale   weights in 4 bits with one scale for a row, or INT8 with one for the tensor; exact inputs
  flat N    weights and inputs in INT8, N scales for a row and for a token, each for the same number of columns
  apart C   flat 1, and up to C columns with large inputs are calculated apart with inputs in half, as in build_t_muse_apart
  flat N g  before that, every 256 columns of the inputs are divided by a constant of the layer and the weights multiplied by it
"""
import struct
import sys

import numpy as np

PARTS = 1, 2, 4
TENSORS = {0: ("ffn_gate", "ffn_up"), 1: ("ffn_down",), 2: ("attn_q", "attn_k", "attn_v", "attn_gate"), 3: ("attn_output",)}
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class Weights:
    def __init__(self, path):
        self.file = f = open(path, "rb")
        f.read(8)
        tensors, keys = struct.unpack("<QQ", f.read(16))
        align = 32
        for _ in range(keys):
            key, value = self.text(), self.value(*struct.unpack("<I", f.read(4)))
            if key == b"general.alignment":
                align, = struct.unpack("<I", value)
        self.tensors = {}
        for _ in range(tensors):
            name, (d,) = self.text().decode(), struct.unpack("<I", f.read(4))
            shape = struct.unpack(f"<{d}Q", f.read(8*d))
            self.tensors[name] = (shape, *struct.unpack("<IQ", f.read(12)))
        self.base = (f.tell() + align - 1)//align*align

    def text(self):
        return self.file.read(struct.unpack("<Q", self.file.read(8))[0])

    def value(self, kind):
        if kind == 8:
            return self.text()
        if kind != 9:
            return self.file.read(SIZES[kind])
        kind, count = struct.unpack("<IQ", self.file.read(12))
        return [self.value(kind) for _ in range(count)]

    def rows(self, name, count):
        """Some rows of a Q4_K or Q4_0 tensor as FP64, and the scale of each block."""
        (columns, rows), kind, at = self.tensors[name]
        if kind == 2:       # 32 weights: the scale, then 16 bytes with two codes each
            out, steps = [], []
            for row in np.linspace(0, rows - 1, min(count, rows)).astype(int):
                self.file.seek(self.base + at + int(row)*(columns//32*18))
                b = np.frombuffer(self.file.read(columns//32*18), np.uint8).reshape(-1, 18)
                d = np.abs(b[:, :2].copy().view(np.float16).astype(np.float64))
                sign = np.sign(b[:, :2].copy().view(np.float16).astype(np.float64))
                out.append(((np.concatenate([b[:, 2:] & 15, b[:, 2:] >> 4], 1).astype(np.float64) - 8)*d*sign).reshape(-1))
                steps.append(np.maximum(d[:, 0], 1e-30))
            return np.array(out), np.array(steps)
        if kind != 12:
            raise SystemExit(f"{name} is neither Q4_K nor Q4_0")
        size, out, steps = columns//256*144, [], []
        for row in np.linspace(0, rows - 1, min(count, rows)).astype(int):
            self.file.seek(self.base + at + int(row)*size)
            b = np.frombuffer(self.file.read(size), np.uint8).reshape(-1, 144)
            head, s, q = b[:, :4].copy().view(np.float16).astype(np.float64), b[:, 4:16], b[:, 16:].reshape(-1, 4, 32)
            scale = np.concatenate([s[:, :4] & 63, (s[:, 8:] & 15) | (s[:, :4] >> 6 << 4)], 1)
            low = np.concatenate([s[:, 4:8] & 63, (s[:, 8:] >> 4) | (s[:, 4:8] >> 6 << 4)], 1)
            codes = np.stack([q & 15, q >> 4], 2).reshape(-1, 8, 32)       # each 32 bytes hold 32 low, then 32 high values
            out.append((codes*(head[:, :1]*scale)[:, :, None] - (head[:, 1:]*low)[:, :, None]).reshape(-1))
            steps.append(head[:, 0]*scale[:, 0])
        return np.array(out), np.array(steps)


def scan(model):
    """For every row: largest over smallest block scale, and the step of a common INT8 scale over the rms step of Q4_K itself."""
    weights, uneven = Weights(model), 0
    file = np.memmap(model, np.uint8, "r")
    for name, (shape, kind, at) in weights.tensors.items():
        if kind != 12:
            continue
        blocks = shape[0]//256
        data = file[weights.base + at:weights.base + at + shape[1]*blocks*144].reshape(-1, 144)
        for from_ in range(0, len(data), blocks << 16):
            b = np.array(data[from_:from_ + (blocks << 16), :16])
            head, s = b[:, :4].copy().view(np.float16).astype(np.float32), b[:, 4:]
            scale = np.concatenate([s[:, :4] & 63, (s[:, 8:] & 15) | (s[:, :4] >> 6 << 4)], 1)
            low = np.concatenate([s[:, 4:8] & 63, (s[:, 8:] >> 4) | (s[:, 4:8] >> 6 << 4)], 1)
            uneven += int(((scale != scale[:, :1]).any(1) | (low != low[:, :1]).any(1)).sum())
            d, m = (head[:, 0]*scale[:, 0]).reshape(-1, blocks), (head[:, 1]*low[:, 0]).reshape(-1, blocks)
            step = np.maximum(np.abs(m), np.abs(15*d - m)).max(1)/127
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio, rounding = np.abs(d).max(1)/np.abs(d).min(1), step/np.sqrt((d*d).mean(1))
            yield name, from_//blocks, ratio, rounding
    print(f"blocks whose eight groups differ: {uneven}")


def report_scan(model):
    ratios, steps, worst = {}, {}, []
    for name, first, ratio, step in scan(model):
        kind = name.split(".")[-2]
        ratios.setdefault(kind, []).append(ratio)
        steps.setdefault(kind, []).append(step)
        for i in np.argsort(-np.nan_to_num(ratio, nan=0, posinf=1e30))[:3]:
            worst.append((float(ratio[i]), float(step[i]), name, first + int(i)))
    print("kind: rows; largest over smallest block scale: median, 99.9%, largest; common step over Q4_K's own step: median, 99.9%, largest")
    for kind in ratios:
        a, b = np.concatenate(ratios[kind]), np.concatenate(steps[kind])
        print(f"  {kind:12} {len(a):8}  {np.median(a):.2f} {np.quantile(a, .999):.2f} {a.max():.2f}  {np.median(b):.3f} {np.quantile(b, .999):.3f} {b.max():.3f}  not a number: {int((~np.isfinite(a)).sum())}")
    print("rows that differ most")
    for ratio, step, name, row in sorted(worst, reverse=True)[:12]:
        print(f"  {name} row {row}: scales {ratio:.2f}, step {step:.3f}")


def rounded(v, parts, top=127):
    """INT8 with one scale for each part of a row. top=7 is 4 bits."""
    p = v.reshape(len(v), parts, -1)
    step = np.maximum(np.abs(p).max(2, keepdims=True), 1e-30)/top
    return (np.rint(p/step)*step).reshape(v.shape)


def picked(x, most):
    """The columns that kernel_mp_apart_pick takes out of these tokens, at most 128 of them."""
    groups = x.reshape(len(x), -1, 64)[:, ::4]
    size = np.sqrt((groups*groups).sum((1, 2)))
    peak = (np.abs(x)*np.where(size > 0, 1/np.maximum(size, 1e-15), 0)[:, None]).max(0)
    classes = np.clip(np.floor(np.log2(np.maximum(peak, 1e-30))*32) + 320, 0, 511).astype(int)
    above = np.bincount(classes, minlength=513)[::-1].cumsum()[::-1]       # columns in this class and the higher ones
    return classes >= np.argmax(above <= most)


def apart(x, w, most):
    out = np.empty((len(x), len(w)))
    whole = rounded(w, 1)
    for n in range(0, len(x), 128):
        part = x[n:n + 128]
        large = picked(part, most)
        top = np.maximum(np.abs(part[:, large]).max(1, initial=0), 1e-30)[:, None]
        out[n:n + 128] = rounded(np.where(large, 0, part), 1) @ whole.T + (part[:, large]/top).astype(np.float16).astype(np.float64)*top @ whole[:, large].T
    return out


def ways(x, w):
    half = w.astype(np.float16).astype(np.float64)
    yield "stock", x @ half.T
    yield "half", x.astype(np.float16).astype(np.float64) @ half.T
    yield "wide", rounded(x, x.shape[1]//256) @ w.T
    yield "row 8 bits", x.astype(np.float16).astype(np.float64) @ rounded(w, 1).T      # Neural Engine: 8-bit weights with one scale per row, half inputs
    yield "row 4 bits", x @ rounded(w, 1, 7).T                  # a second copy with half the memory
    yield "one scale", x @ rounded(w.reshape(1, -1), 1).reshape(w.shape).T      # for all the rows that are compared
    top = np.abs(x).reshape(len(x), -1, 256).max(2)
    level = np.sqrt((top[4:]**2).mean(0))       # a constant of the layer; the first tokens are left out, they are unusual
    level = np.repeat(np.sqrt(level/level.mean()), 256)
    for parts in PARTS:
        if x.shape[1]//256 % parts == 0:
            yield f"flat {parts}", rounded(x, parts) @ rounded(w, parts).T
            yield f"flat {parts} g", rounded(x/level, parts) @ rounded(w*level, parts).T
    for most in (64, 128, 256):
        yield f"apart {most}", apart(x, w, most)
    yield "flat 1, w only", x @ rounded(w, 1).T
    yield "flat 1, x only", rounded(x, 1) @ w.T


def records(path):
    with open(path, "rb") as f:
        while head := f.read(20):
            text, layer, kind, tokens, columns = struct.unpack("<5i", head)
            f.read(4*tokens)
            yield text, layer, kind, np.frombuffer(f.read(4*tokens*columns), np.float32).reshape(tokens, columns).astype(np.float64)


def main(model, inputs, rows=1024):
    weights, errors, spread, peaks = Weights(model), {}, {}, {}
    cache, skipped = {}, set()
    for text, layer, kind, x in records(inputs):
        top = np.abs(x).max(1)/np.sqrt((x*x).mean(1))
        peaks.setdefault(kind, []).append((np.median(top), top[4:].max(), top[:4].max(), layer))
        for name in TENSORS[kind]:
            full = f"blk.{layer}.{name}.weight"
            if full not in weights.tensors:         # some layers of hybrid models have other attention tensors
                skipped.add(name)
                continue
            if full not in cache:
                cache[full] = weights.rows(full, int(rows))
                s = cache[full][1]
                spread.setdefault(name, []).extend(s.max(1)/s.min(1))
            w = cache[full][0]
            exact = x @ w.T
            size = np.sqrt((exact*exact).mean(1))
            for way, result in ways(x, w):
                e = np.sqrt(((result - exact)**2).mean(1))/size
                errors.setdefault(name, {}).setdefault(way, []).append((np.sqrt((e[4:]**2).mean()), e[4:].max(), e[:4].max(), layer, text))
    print("missing in some layers:", " ".join(sorted(skipped)) or "nothing")
    print("largest over smallest block scale in a row: median, 99%, largest")
    for name, s in spread.items():
        print(f"  {name:12} {np.median(s):.2f} {np.quantile(s, .99):.2f} {max(s):.2f}")
    print("largest input of a token over its rms: median, largest, largest of the first four tokens (layer)")
    for kind, p in peaks.items():
        print(f"  {'/'.join(TENSORS[kind]):32} {np.median([a[0] for a in p]):.1f} {max(a[1] for a in p):.1f} {max(a[2] for a in p):.1f} ({max(p, key=lambda a: a[2])[3]})")
    print("relative rms error: all layers, the worst layer, the worst single token, the worst of the first four tokens of a text")
    for name, table in errors.items():
        for way, e in table.items():
            worst = max(e)
            print(f"  {name:12} {way:15} {np.sqrt(np.mean([a[0]**2 for a in e])):.1e}  {worst[0]:.1e} (layer {worst[3]})  {max(a[1] for a in e):.1e}  {max(a[2] for a in e):.1e}")


if __name__ == "__main__":
    if not 3 <= len(sys.argv) <= 4:
        raise SystemExit(__doc__)
    report_scan(sys.argv[1]) if sys.argv[2] == "scan" else main(*sys.argv[1:])
