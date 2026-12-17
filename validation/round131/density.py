"""Force extra exact FP32 source reads at controlled intervals."""

import torch
from storage import get
from sweep import save


def experiments(w, x):
    m, k = w.shape
    src = w.float()
    lo = torch.empty_like(w, dtype=torch.uint8)
    hi = torch.empty(m, k // 4, device="mps", dtype=torch.int16)
    lib = get(111, 4)
    for interval in (0, 1024, 512, 256, 128, 64, 32):
        lib.pack(w, lo, hi, threads=m * k // 4, group_size=128)
        if interval:
            hi.view(-1)[::interval].fill_(-1)

        def launch():
            y = x.new_empty(m)
            lib.project(lo, hi, src, x, y, k // 4, threads=m * 32, group_size=128)
            return y

        yield f"every_{interval}" if interval else "unmodified", launch


if __name__ == "__main__":
    save(experiments)
