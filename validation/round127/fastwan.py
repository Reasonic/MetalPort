"""Screen exact, full-token scheduling choices on a pretrained FastWan layer."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from benchmark_fastwan_block import capture
from wan_trials import encode, fastwan, mx, release, session, torch


def run():
    mx.set_cache_limit(768 << 20)
    cfg = json.loads(Path("evidence/performance/fastmetal-paired.json").read_text())[
        "settings"
    ]
    ctx = encode([cfg["prompt"]]).half()
    release()
    model = fastwan(rows=8192, head_chunk=1, kv_stride=1)
    layer, inputs = capture(model, ctx, cfg)
    choices = {
        "baseline": (8192, 1, False),
        "four_heads": (8192, 4, False),
        "all_heads": (8192, 12, False),
        "larger_chunks": (16384, 1, False),
        "joined_four": (8192, 4, True),
    }

    def invoke(name):
        args = list(inputs)
        args[4], args[6], layer.join_queries = choices[name]
        mx.synchronize()
        t = perf_counter()
        y = layer.chunked(*args)
        mx.eval(y)
        mx.synchronize()
        return y, perf_counter() - t

    ref, _ = invoke("baseline")
    table = {name: dict(seconds=[], exact=True) for name in choices}
    names = list(choices)
    for i in range(-1, len(names)):
        for name in names[i:] + names[:i]:
            y, elapsed = invoke(name)
            table[name]["exact"] &= bool(mx.array_equal(y, ref).item())
            if i >= 0:
                table[name]["seconds"].append(elapsed)
        print(i, flush=True)
    for row in table.values():
        row["median_s"] = median(row["seconds"])
    return dict(
        chip=torch.backends.mps.get_name(),
        mlx=mx.__version__,
        tokens=inputs[0].shape[1],
        seed=cfg["seed"],
        modes=table,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    assert __debug__ and not args.out.exists()
    torch.set_num_threads(4)
    with session("mps"):
        result = run()
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print({k: (r["median_s"], r["exact"]) for k, r in result["modes"].items()})
