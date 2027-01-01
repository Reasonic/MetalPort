"""Fails if the end of a command buffer cuts a group of steps that one of our kernels needs whole.

  python -m validation.gguf.group_check PROBE GGUF TEXT      PROBE is t_qwen4_check.cpp, built beside the libraries of the build to test

Counts every kernel of every graph twice, with blocks as usual and with the whole graph in one block (build_t_kernel_count.py), for prompts
of 65, 600 and 2,048 tokens and checks of 1, 2, 4 and 8 rows. It uses the graphics chip for about half a minute, but compares no times.
Run it after every new kernel for a group of steps, in fast and in exact mode.
"""
import os
import re
import subprocess
import sys

RUNS = ((65, "1", "2"), (600, "4"), (2048, "8"))
FIRST = 1              # the first block of a check stays short so that the chip starts early: it may cut one group


def graphs(text):
    """[(steps, blocks, {kernel: times})] in the order of the graphs."""
    out = []
    for line in text.splitlines():
        if m := re.match(r"MPKERNELS graph (\d+) steps (\d+) blocks", line):
            out.append((int(m[1]), int(m[2]), {}))
        elif out and (m := re.match(r"MPKERNEL (\S+) (\d+)", line)):
            out[-1][2][m[1]] = int(m[2])
    return out


def compare(blocks, whole):
    """Lines about every graph that sends other kernels when it is cut. More than FIRST of one kernel is an error."""
    if not blocks or [g[0] for g in blocks] != [g[0] for g in whole]:
        return ["the two runs did not send the same graphs"]
    if any(g[1] != 1 for g in whole) or all(g[1] == 1 for g in blocks):
        return ["the switch for one block had no effect"]
    bad = []
    for i, (a, b) in enumerate(zip(blocks, whole)):
        lines = [f"graph {i}: {k} {a[2].get(k, 0)} times, {b[2].get(k, 0)} in one block" for k in sorted({*a[2], *b[2]}) if abs(a[2].get(k, 0) - b[2].get(k, 0)) > FIRST]
        bad += lines
    return bad


def main(probe, gguf, text):
    bad = 0
    for prompt, *rows in RUNS:
        seen = []
        for e in ({}, {"MP_TRACE_WHOLE": "1"}):
            r = subprocess.run([probe, gguf, text, str(prompt), "-", *rows], env={**os.environ, "MP_CHECKS": "2", "MP_TRACE_KERNELS": "1", **e}, capture_output=True, text=True, errors="replace")
            if r.returncode:
                sys.exit(f"the probe failed: {r.stderr[-300:]}")
            seen.append(graphs(r.stderr))
        lines = compare(*seen)
        bad += len(lines)
        print(f"prompt {prompt}, checks of {' and '.join(rows)} rows: {len(seen[0])} graphs,", "nothing cut" if not lines else "CUT", *lines, sep="\n   " if lines else " ")
    return bad


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    sys.exit(1 if main(*sys.argv[1:]) else 0)
