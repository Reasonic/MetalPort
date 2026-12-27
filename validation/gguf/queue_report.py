"""Split graph time into CPU encoding, GPU execution and GPU starvation."""
import json
import sys
from collections import defaultdict
from statistics import median


def graphs(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[int(r[0])].append(r)
    for serial, g in sorted(groups.items()):
        g.sort(key=lambda r: r[3])
        nodes = int(g[0][1])
        if int(g[0][3]) or int(g[-1][4]) != nodes or any(a[4] != b[3] for a, b in zip(g, g[1:])):
            raise ValueError("Incomplete graph")
        idle = starved = 0.0
        for a, b in zip(g, g[1:]):
            gap = max(0.0, b[8] - a[9])
            idle += gap
            # Only time before the next buffer was committed is the CPU's fault.
            starved += max(0.0, min(b[8], b[7]) - a[9])
        yield dict(serial=serial, nodes=nodes, rows=int(g[0][2]), buffers=len(g), enter=g[0][5],
                   encode=sum(r[7] - r[6] for r in g), encode_end=g[-1][7],
                   gpu=sum(r[9] - r[8] for r in g), first=g[0][8] - g[0][5],
                   idle=idle, starved=starved, wall=g[-1][9] - g[0][5], tail=g[-1][9] - g[-1][7])


if __name__ == "__main__":
    for path in sys.argv[1:]:
        data = json.load(open(path))
        kinds = defaultdict(list)
        for g in graphs(data["queue"]):
            kinds[g["nodes"], g["rows"]].append(g)
        print(path.split("/")[-1], "target", round(data["stats"]["target_ms"]), "wall", round(data["stats"]["wall_ms"]))
        for key, gs in sorted(kinds.items(), key=lambda x: -sum(g["wall"] for g in x[1]))[:9]:
            print(f"  nodes={key[0]:5} rows={key[1]:6} n={len(gs):4} total={sum(g['wall'] for g in gs):7.0f} ms |",
                  " ".join(f"{k}={median(g[k] for g in gs):.2f}" for k in ("wall", "first", "encode", "gpu", "idle", "starved", "tail", "buffers")))
