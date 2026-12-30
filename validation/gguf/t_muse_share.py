"""Is the Neural Engine exact enough for a share of Muse's feed-forward products? Real weights and real inputs, no GPU.

usage: python -m validation.gguf.t_muse_share MUSE_Q4_K.gguf INPUTS.bin FOLDER [LAYER,LAYER]

The plan. museApart multiplies INT8 inputs, one scale per token, with INT8 weights, one scale per row, and calculates the few
columns with large inputs on their own. The Neural Engine can take over a part of exactly this product:

  gate, up   some of the rows. The inputs are those that the GPU has prepared for its own rows
  down       WIDTH = 6,656 of the 19,968 columns for all rows, as it is slow with rows of more than about 8,000 columns

The GPU unpacks these weights into INT8 for each product, so no second copy of the model is needed. It also calculates the
columns taken out, multiplies the Neural Engine's results with the scales of token and row, and adds the parts.

Printed is the error as a part of the rms of the exact results of each token, as in t_muse_flat:
  GPU       the product as museApart calculates it, all sums in FP64
  NE        the same with the sums of the Neural Engine
  own       the distance between these two, so what the Neural Engine adds
INPUTS.bin comes from t_muse_inputs.cpp and has 64 tokens of two texts.
"""
from pathlib import Path
import subprocess
import sys

import numpy as np

from .t_muse_flat import Weights, picked, records

WIDTH, TOKENS, UNIT = 6656, 1024, 2.0**-15


def codes(v):
    """INT8 with one scale for each row."""
    step = np.maximum(np.abs(v).max(1, keepdims=True), 1e-30)/127
    return np.rint(v/step).astype(np.int8), step


def prepare(x, most):
    """What the GPU does with the inputs of up to 128 tokens: codes without the large columns, their scales, and these columns."""
    large = picked(x, most)
    q, step = codes(np.where(large, 0, x))
    return q, step, large


def product(x, w, most, sums):
    """x times w with the flat sums from a function of the two code matrices."""
    q, sx, large = prepare(x, most)
    p, sw = codes(w)
    top = np.maximum(np.abs(x[:, large]).max(1, initial=0), 1e-30)[:, None]
    return sums(q, p)*sx*sw.T + (x[:, large]/top).astype(np.float16).astype(np.float64)*top @ (p[:, large]*sw).T


def exactly(q, p):
    return q.astype(np.float64) @ p.astype(np.float64).T


class Engine:
    """The program of t_muse_ane.mm for products of one size, kept open."""
    def __init__(self, tool, folder, columns, rows):
        self.folder, self.rows, self.times = Path(folder), rows, []
        self.p = subprocess.Popen([tool, folder, "files"], env={"MP_SHAPE": f"{columns},{rows}"}, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.where = self.p.stdout.readline().strip()

    def __call__(self, q, p):
        names = [self.folder/n for n in ("x.bin", "w.bin", "y.bin")]
        np.concatenate([q, np.zeros((TOKENS - len(q), q.shape[1]), np.int8)]).tofile(names[0])
        p.tofile(names[1])
        print(*names, file=self.p.stdin, flush=True)
        line = self.p.stdout.readline()
        if not line.endswith("ms\n"):
            raise SystemExit(line)
        self.times.append(float(line.split()[0]))
        return np.fromfile(names[2], np.float16).reshape(TOKENS, self.rows)[:len(q)].astype(np.float64)/UNIT

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def main(model, inputs, folder, layers=""):
    from . import t_muse_ane

    folder = Path(folder).resolve()
    if (done := t_muse_ane.main(folder, "build")).returncode:
        raise SystemExit(done.stderr)
    weights, engine, errors = Weights(model), Engine(folder/"t_muse_ane", folder, WIDTH, WIDTH), {}
    print(engine.where, flush=True)
    wanted = {int(n) for n in layers.split(",")} if layers else None
    np.seterr(all="ignore")      # Apple's matrix product sets floating point flags without a reason. The results are checked below
    distance = lambda a, b, size: np.sqrt(((a - b)**2).mean(1))/size
    for text, layer, kind, x in records(inputs):
        if kind > 1 or wanted and layer not in wanted:
            continue
        for name in ("ffn_gate", "ffn_up") if kind == 0 else ("ffn_down",):
            w, _ = weights.rows(f"blk.{layer}.{name}.weight", WIDTH)      # of gate and up a third of the rows, spread evenly
            for part in range(0, w.shape[1], WIDTH):
                a, b = x[:, part:part + WIDTH], w[:, part:part + WIDTH]
                most = 64 if kind == 0 else 128
                exact, gpu, ne = a @ b.T, product(a, b, most, exactly), product(a, b, most, engine)
                if not all(np.isfinite(v).all() for v in (exact, gpu, ne)):
                    raise SystemExit(f"layer {layer} {name}: not a number")
                size = np.maximum(np.sqrt((exact*exact).mean(1)), 1e-30)
                e = distance(gpu, exact, size), distance(ne, exact, size), distance(ne, gpu, size)
                errors.setdefault(name, []).append([layer, text, part//WIDTH, *(v for d in e for v in (float(np.sqrt((d*d).mean())), float(d.max())))])
    engine.close()
    print("relative rms error: all layers, worst layer, worst token")
    for name, rows in errors.items():
        for i, way in enumerate(("GPU", "NE", "own")):
            v = np.array([r[3 + 2*i:5 + 2*i] for r in rows])
            print(f"  {name:9} {way:4} {np.sqrt((v[:, 0]**2).mean()):.2e}  {v[:, 0].max():.2e} (layer {rows[int(v[:, 0].argmax())][0]})  {v[:, 1].max():.2e}")
    print(f"{len(engine.times)} products, median {np.median(engine.times):.1f} ms, {WIDTH*WIDTH*TOKENS/np.median(engine.times)/1e9:.1f} T products/s")
    return errors


if __name__ == "__main__":
    if not 4 <= len(sys.argv) <= 5:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
