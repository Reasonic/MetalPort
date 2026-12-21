"""Conservative data and control dependencies for translated SM89 returns.

A slice with no memory reads can only vary with the launch, parameters and
instruction semantics. Keep every possible definition across joins and loops.
This analysis is offline only and never removes runtime range or safety checks.
"""

import re
from collections import defaultdict

REG = re.compile(r"%(?:[a-z]+[0-9]+|(?:n?tid|n?ctaid)\.[xyz])\b")


def _dominators(edges, start):
    """Immediate dominators by reverse-postorder fixed point."""
    order = []
    todo = [(start, False)]
    visited = set()
    pred = defaultdict(set)
    while todo:
        node, post = todo.pop()
        if post:
            order.append(node)
        elif node not in visited:
            visited.add(node)
            todo.append((node, True))
            for child in edges[node]:
                pred[child].add(node)
                todo.append((child, False))
    rank = {b: i for i, b in enumerate(order)}
    result = {start: start}
    changed = True
    while changed:
        changed = False
        for node in reversed(order[:-1]):
            known = [p for p in pred[node] if p in result]
            parent = known.pop()
            for p in known:
                while p != parent:
                    if rank[p] < rank[parent]:
                        p = result[p]
                    else:
                        parent = result[parent]
            if result.get(node) != parent:
                result[node] = parent
                changed = True
    return result


class ReturnSlice:
    """Single-entry translated PTX, direct branches and single-result ops only."""

    def __init__(self, src):
        self.lines = src.splitlines()
        lines = self.lines
        start = lines.index("{") + 1
        while lines[start].startswith(".reg "):
            start += 1
        end = lines.index("}", start)
        labels = {s[:-1]: i for i, s in enumerate(lines) if s.endswith(":")}
        heads = {start, end, *labels.values()}
        edges = {}
        self.defs = {}
        self.uses = {}
        self.roots = {}
        for i in range(start, end):
            line = lines[i]
            # PTX uses temporary pair moves for the halves of an f64.
            if m := re.fullmatch(
                r"\{ \.reg \.b32 %temp; mov\.b64 \{(%r\d+|%temp), (%r\d+|%temp)\}, (%fd\d+); \}",
                line,
            ):
                (self.defs[i],) = [x for x in m.groups()[:2] if x != "%temp"]
                self.uses[i] = [m[3]]
                continue
            if m := re.fullmatch(r"mov\.b64 (%fd\d+), \{(%r\d+), (%r\d+)\};", line):
                self.defs[i] = m[1]
                self.uses[i] = [m[2], m[3]]
                continue
            if line.endswith(":"):
                continue
            if line in ("ret;", "trap;"):
                edges[i] = [end]
            elif match := re.fullmatch(r"(@!?%p\d+ )?bra (\w+);", line):
                edges[i] = [labels[match[2]]]
                if match[1]:
                    self.uses[i] = REG.findall(match[1])
                    edges[i].append(i + 1)
            elif line.startswith("st.global."):
                # All memory loads are unknown, including loads after stores.
                continue
            else:
                m = re.fullmatch(r"([a-z0-9.]+) (%[a-z]+\d+), ([^;{}]+);", line)
                if not m:
                    raise ValueError(f"Unhandled PTX instruction {line}")
                op, dst, operands = m.groups()
                self.defs[i] = dst
                if op.startswith("ld.param."):
                    arg = re.fullmatch(r"\[arg(\d+)(?:\+\d+)?\]", operands)
                    if not arg:
                        raise ValueError(line)
                    self.roots[i] = ("arg", int(arg[1]))
                elif op.startswith(("ld.global.", "atom.")):
                    self.roots[i] = ("memory", i)
                else:
                    if op.split(".")[0] not in {
                        "mov",
                        "cvt",
                        "cvta",
                        "add",
                        "sub",
                        "mul",
                        "mad",
                        "fma",
                        "neg",
                        "abs",
                        "setp",
                        "selp",
                        "and",
                        "or",
                        "xor",
                        "shl",
                        "shr",
                        "not",
                        "min",
                        "max",
                        "rcp",
                        "rsqrt",
                        "ex2",
                    } or operands.count("%") != len(REG.findall(operands)):
                        raise ValueError(line)
                    self.uses[i] = REG.findall(operands)
                continue
            heads.add(i + 1)
        heads = sorted(heads)
        self.owner = {}
        self.pred = defaultdict(set)
        self.last = {}
        flow = {}
        for b, n in zip(heads, heads[1:]):
            self.last[b] = n - 1
            for i in range(b, n):
                self.owner[i] = b
            flow[b] = edges.get(n - 1, [n])
            for c in flow[b]:
                self.pred[c].add(b)
        post = _dominators(self.pred, end)
        if set(post) != set(heads):
            raise ValueError("Blocks without an exit")
        self.control = defaultdict(set)
        for b, children in flow.items():
            for c in children:
                while c != post[b]:
                    self.control[c].add(self.last[b])
                    c = post[c]
        self.start = start
        self.cache = {}

    def origins(self, i, reg):
        key = (i, reg)
        if key not in self.cache:
            todo = [(self.owner[i], i)]
            seen = set()
            out = set()
            while todo:
                block, before = todo.pop()
                if (block, before) in seen:
                    continue
                seen.add((block, before))
                for j in range(before - 1, block - 1, -1):
                    if self.defs.get(j) == reg:
                        out.add(j)
                        break
                else:
                    if block == self.start:
                        raise ValueError(f"Unbound register {reg} at {i}")
                    todo.extend((b, self.last[b] + 1) for b in self.pred[block])
            self.cache[key] = out
        return self.cache[key]

    def read_set(self, target):
        todo = [target]
        seen = set()
        roots = defaultdict(set)
        while todo:
            i = todo.pop()
            if i in seen:
                continue
            seen.add(i)
            todo.extend(self.control[self.owner[i]])
            if i in self.roots:
                k, v = self.roots[i]
                roots[k].add(v)
            for reg in self.uses.get(i, ()):
                if "." in reg:
                    roots["launch"].add(reg)
                else:
                    todo.extend(self.origins(i, reg))
        return {k: sorted(v) for k, v in roots.items()}
