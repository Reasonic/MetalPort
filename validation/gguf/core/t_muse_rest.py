"""Where a prompt waits: t_muse_rest.py FILE... reads what t_muse_rest wrote with REST_TIMES. Milliseconds, in layers 0 to 3, 4 to 15 and 16 to 51.

work: a unit's own jobs. late: between the moment everything a job needs was there and its start, so the cost of handing over. For the GPU also how much of that
passed before its submission was committed by our thread (sent) and before the system was through with it (system).
"""
import sys

UNITS = ("GPU", "Neural Engine", "processor")


def read(path):
    jobs = ([], [], [])
    for line in open(path):
        unit, ready, scheduled, start, end, name = line.rstrip("\n").split(" ", 5)
        jobs[int(unit)].append((float(ready), float(scheduled), float(start), float(end), name))
    return jobs


def parts(jobs):
    """{(unit, what): [ms in each group of layers]}"""
    out = {}
    def add(unit, what, i, count, ms):
        layer = i*52//count
        out.setdefault((unit, what), [0.0, 0.0, 0.0])[0 if layer < 4 else 1 if layer < 16 else 2] += ms
    for u, unit in enumerate(UNITS):
        before = 0.0
        for i, (ready, scheduled, start, end, name) in enumerate(jobs[u]):
            n = len(jobs[u])
            add(unit, "work", i, n, end - start)
            if u:       # a lane's job needs the lane free and the GPU's submission before it
                there = max([ready] + [j[3] for j in jobs[0] if j[3] <= start][-1:])
                add(unit, "late", i, n, max(0.0, start - there))
            else:
                there = before
                for v in (1, 2):
                    if "after " + UNITS[v] in name:
                        there = max([there] + [j[3] for j in jobs[v] if j[3] <= start][-1:])
                add(unit, "late", i, n, max(0.0, start - there))
                add(unit, "late, sent", i, n, max(0.0, min(ready, start) - there))
                add(unit, "late, system", i, n, max(0.0, min(scheduled, start) - max(ready, there)))
            before = max(before, end)
    return out


if __name__ == "__main__":
    for path in sys.argv[1:]:
        jobs = read(path)
        print(f"{path}: {max(j[3] for u in jobs for j in u):.0f} ms, jobs {' '.join(str(len(u)) for u in jobs)}")
        for (unit, what), ms in parts(jobs).items():
            print(f"    {unit:14s} {what:13s}" + "".join(f"{x:9.1f}" for x in ms) + f"   together {sum(ms):7.1f}")
