"""Check translated integer skip predicates with optional Z3 bit vectors.

Proofs are conditional on the stated field ABI. Unknowns widen the search.
No fact derived here changes execution or applies to arbitrary CUDA callers.
"""

import argparse
import hashlib
import json
import re
import struct
from collections import Counter
from math import prod
from pathlib import Path

import z3 as z

from metalport.compiler import sass

from .return_slice import ReturnSlice
from .sm89_continuations import layout, offsets
from .verify_return_panel import ROOT, audit

# Each tuple lists positive factors of a materialized tensor extent (or
# a grid of rows within one). Every subproduct is therefore in [1,2^26].
# Positions refer to the *pinned field kernel* parameters, not model names.
EXTENTS = {
    "p134": [(2, 3, 4)],
    "p197": [(4, 5, 6)],
    "r102": [(6, 7, 8)],
    "p142": [(2, 3, 4)],
    "r12": [(1, 2, 3)],
    "p8": [(3,)],
    "p30": [(4,)],
    "p45": [(3,)],
    "p130": [(3,)],
    "p39": [(8, 9, 10, 11)],
    "p68": [(8, 9, 10, 11)],
    "p56": [(2, 3, 4), (6, 7, 8)],
    "p122": [(2, 3, 4), (6, 7, 8)],
    "p66": [(2,)],
    "p69": [(9, 10)],
    "p81": [(9, 10)],
    "p92": [(6, 7)],
    "p139": [(6, 7)],
    "p78": [(3, 4, 5), (6,)],
    "p80": [(4,), (5,)],
    "p87": [(5, 6, 7, 9), (5, 6, 8, 9)],
    "p90": [(2,)],
    "p102": [(3, 4, 5, 7)],
    "p104": [(4, 5, 6)],
    "p129": [(2, 3)],
    "p131": [(0,), (1,)],
    "p145": [(2, 3, 4)],
    "p150": [(0,), (2, 3, 4, 5, 6, 6)],
    "p169": [(6, 7)],
    "r42": [(2, 3, 3), (2, 4)],
    "p105": [],
    "r6": [(7, 8, 9), (7, 8, 8)],
    "r37": [(4, 6)],
    "r93": [(2, 3, 4, 5)],
}
LIMIT = 1 << 26


def resize(x, n, signed=False):
    if x.size() >= n:
        return z.Extract(n - 1, 0, x)
    return (z.SignExt if signed else z.ZeroExt)(n - x.size(), x)


def width(r):
    return 64 if r.startswith(("%d", "%fd")) else 32


class Check:
    """Backward bit-vector interpreter for one branch or inductive edge.

    All register values are words, including floating-point bit patterns.
    Unknown definitions are independent. A repeated use of one definition
    within an iteration reuses the same expression. Every conditional fact
    belongs to this query alone.
    """

    def __init__(self, graph, name, shape=None):
        if not __debug__:
            raise RuntimeError("Run with assertions enabled")
        assert not shape or name == "p78"
        self.shape = shape
        self.seeds = []
        self.graph = graph
        self.name = name
        self.limits = []
        self.unknown = 0
        self.cuts = {}
        for label, rules in INVARIANTS.get(name, {}).items():
            header = graph.lines.index(label + ":")
            words = {}

            def at(reg):
                key = "%r" + str(reg)
                if key not in words:
                    words[key] = self.fresh(key)
                return words[key]

            self.limits.extend(invariant(at, rules, shape))
            if shape:
                # The induction gives r20 <= 5*bound. Expose only that
                # word width to Z3, widening to every value of that width.
                bits = (5 * max(shape[3:])).bit_length()
                words["%r20"] = resize(resize(words["%r20"], bits), 32)
                for reg, constant in constants(label, shape).items():
                    words["%r" + str(reg)] = z.BitVecVal(constant, 32)
            self.cuts[header] = words
        self.params = {}
        self.extents = EXTENTS.get(name, [])
        self.terms = {}

        self.cache = {}
        self.launch = {}
        for k in ["%tid.x", "%ctaid.x", "%ntid.x", "%nctaid.x"]:
            var = z.BitVec(k[1:], 32)
            self.launch[k] = var
            self.limits.append(
                z.ULE(var, LIMIT - 1 if k in ("%tid.x", "%ctaid.x") else LIMIT)
            )
        self.limits.extend(
            [
                z.ULT(self.launch["%tid.x"], self.launch["%ntid.x"]),
                z.ULT(self.launch["%ctaid.x"], self.launch["%nctaid.x"]),
            ]
        )
        if name == "p104":
            self.limits.append(z.ULE(self.launch["%nctaid.x"], LIMIT // 128))
        self.keep = []  # Keep AST IDs in self.terms alive.
        self.block = z.BitVec("block_base", 32)
        self.stride = z.BitVec("grid_stride", 32)
        self.limits.extend([z.ULT(self.block, self.stride), z.ULE(self.stride, LIMIT)])

    def fresh(self, reg):
        self.unknown += 1
        name = f"u{self.unknown}"
        return z.Bool(name) if reg.startswith("%p") else z.BitVec(name, width(reg))

    def param(self, n, bits):
        if self.shape and n in (3, 4, 5, 6):
            return z.BitVecVal(self.shape[n - 3], bits)
        if n not in self.params:
            x = z.BitVec(f"a{n}", bits)
            self.params[n] = x
            if any(n in group for group in self.extents):
                self.limits.extend([z.UGE(x, 1), z.ULE(x, LIMIT)])
                self.terms[x.get_id()] = (n,)
            if self.name in ("p56", "p122") and n in (12, 14):
                self.limits.extend([z.UGE(x, int(n == 14)), z.ULE(x, LIMIT)])
            if self.name == "r42" and n in (4, 6):
                self.limits.append(z.UGE(x, 4 if n == 4 else 1))
                self.limits.append(x > 0)
            if self.name == "p39" and n in (12, 13):
                self.limits.extend(
                    [z.UGE(x, (127 - 26) << 23), z.ULE(x, (127 + 26) << 23)]
                )
        assert self.params[n].size() == bits
        return self.params[n]

    def product(self, x, y, bits, signed):
        a, b = self.terms.get(x.get_id()), self.terms.get(y.get_id())
        for lhs, rhs in ((x, y), (y, x)):
            if rhs.eq(self.launch["%ntid.x"]):
                base = self.launch["%ctaid.x"]
                grid = self.launch["%nctaid.x"]
                if lhs.eq(base):
                    return resize(self.block, bits)
                if lhs.eq(grid):
                    return resize(self.stride, bits)
                if lhs.eq(base + grid) or lhs.eq(grid + base):
                    return resize(self.block + self.stride, bits)
        if a and b:
            terms = Counter(a + b)
            # Replace the bounded product by a fresh independent word.
            # Only the positive extent bound survives this abstraction.
            if any(terms <= Counter(g) for g in self.extents):
                v = self.fresh("%d" if bits == 64 else "%r")
                self.keep.append(v)
                lower = 2 if self.name == "p142" and terms == Counter((2, 4)) else 1
                self.limits.extend([z.UGE(v, lower), z.ULE(v, LIMIT)])
                self.terms[v.get_id()] = a + b
                return v
        return resize(x, bits, signed) * resize(y, bits, signed)

    def value(self, i, r):
        if r in self.launch:
            return self.launch[r]
        if "." in r:
            return self.fresh(r)
        key = (i, r)
        if key not in self.cache:
            self.cache[key] = self.find(i, r)
        return self.cache[key]

    def find(self, i, r):
        # Widen differing definitions and stop at unproved loop backedges.
        g = self.graph
        todo = [(g.owner[i], i)]
        visited = set()
        definitions = set()
        while todo:
            block, end = todo.pop()
            if (block, end) in visited:
                continue
            visited.add((block, end))
            for j in range(end - 1, block - 1, -1):
                if g.defs.get(j) == r:
                    definitions.add(j)
                    break
            else:
                if block in self.cuts:
                    definitions.add(-block)
                    continue
                if not g.pred[block]:
                    return self.fresh(r)
                # If the only write on a diamond is on the fallthrough
                # side, preserve the predicate that selected that write.
                if (self.shape or self.name in ("p56", "p122")) and len(
                    g.pred[block]
                ) == 2:
                    src, arm = sorted(g.pred[block])
                    j = g.last[src]
                    if (
                        arm not in self.cuts
                        and arm == j + 1
                        and g.pred[arm] == {src}
                        and arm < block
                        and g.last[arm] + 1 == block
                        and g.lines[j].startswith("@")
                        and g.lines[j].endswith(" " + g.lines[block][:-1] + ";")
                        and any(g.defs.get(pc) == r for pc in range(arm, block))
                    ):
                        last = max(
                            pc for pc in range(arm, block) if g.defs.get(pc) == r
                        )
                        v = z.If(
                            self.taken(j), self.value(j, r), self.instruction(last, r)
                        )
                        # Other paths to the use may still exist.
                        definitions.add(("join", block))
                        self.cache[("join", block, r)] = v
                        continue
                for b in g.pred[block]:
                    if b >= block:
                        # Skip a loop backedge only if the header dominates
                        # its latch and no register write or cut intervenes.
                        work = [b]
                        inner = set()
                        while work:
                            h = work.pop()
                            if h in inner:
                                continue
                            inner.add(h)
                            if h in self.cuts or any(
                                g.defs.get(pc) == r for pc in range(h, g.last[h] + 1)
                            ):
                                return self.fresh(r)
                            if h != block:
                                if h == g.start:
                                    return self.fresh(r)
                                work.extend(g.pred[h])
                    else:
                        todo.append((b, g.last[b] + 1))
        if not definitions or len(definitions) > 4:
            return self.fresh(r)
        choices = []
        for j in sorted(definitions, key=str):
            if isinstance(j, tuple):
                x = self.cache[(*j, r)]
            elif j < 0:
                x = self.cuts[-j].get(r)
                if x is None:
                    return self.fresh(r)
            else:
                x = self.instruction(j, r)
                if self.shape and g.lines[j].startswith("cvt.u32.u64"):
                    # Constant fold only when all three reciprocal results
                    # give the identical word, independently per operation.
                    for seed in self.seeds:
                        vals = [
                            z.simplify(z.substitute(x, (seed, z.BitVecVal(d, 32))))
                            for d in (0, 1, 2)
                        ]
                        if z.is_bv_value(vals[0]) and all(v.eq(vals[0]) for v in vals):
                            x = vals[0]
                            break
            choices.append(x)
        if len(choices) == 1:
            return choices[0]
        v = self.fresh(r)
        self.limits.append(z.Or(*(v == x for x in choices)))
        return v

    def instruction(self, j, r):
        g = self.graph
        text = g.lines[j]
        if j in g.roots:
            kind, n = g.roots[j]
            if kind == "arg" and re.fullmatch(
                r"ld.param.u(?:32|64) %\w+, \[arg\d+\];", text
            ):
                return self.param(n, width(r))
            v = self.fresh(r)
            if j in {"p30": (47, 70), "p45": (61, 69), "p131": (40, 42, 44, 78)}.get(
                self.name, ()
            ):
                assert text.startswith(
                    "ld.global.u32" if self.name == "p131" else "ld.global.u64"
                )
                self.limits.append(z.ULE(v, LIMIT))
            if (self.name, j) in {("p134", 443), ("p197", 207), ("r102", 207)}:
                assert text.startswith("ld.global.u32")
                self.limits.append(z.ULE(v, 0x7F7FFFFF))
            return v
        # The sigmoid's exp intermediate must be finite and nonnegative
        # on this profile. Widening it and adding one gives [1, 2^129].
        if self.name == "p105" and j == 100:
            assert text == "{ .reg .b32 %temp; mov.b64 {%temp, %r41}, %fd4; }"
            assert g.lines[97] == "add.f64 %fd4, %fd3, %fd2;"
            v = self.fresh(r)
            self.limits.extend([z.UGE(v, 1023 << 20), z.ULE(v, (1023 + 129) << 20)])
            return v
        op = text.split()[0]
        if op not in OPS:
            return self.fresh(r)
        if not self.shape and op in (
            "cvt.rn.f32.u64",
            "cvt.rzi.u64.f32",
            "cvt.rzi.u32.f32",
        ):
            return self.fresh(r)
        if (
            self.name != "p39"
            and op in ("rcp.approx.ftz.f32", "max.f32", "fma.rn.f32")
            and not (self.shape and op == "rcp.approx.ftz.f32")
        ):
            return self.fresh(r)
        typ = op.split(".")[-1]
        bits = int(typ[1:]) if typ != "pred" else 1
        signed = typ.startswith("s")
        args = text.removesuffix(";").split(", ")[1:]

        def operand(a):
            if a.startswith("%"):
                return self.value(j, a)
            return z.BitVecVal(int(a), bits)

        values = list(map(operand, args))
        x = values[0]
        base = op.split(".")[0]
        if self.shape and op in (
            "cvt.rn.f32.u64",
            "rcp.approx.ftz.f32",
            "cvt.rzi.u64.f32",
            "cvt.rzi.u32.f32",
        ):
            x = z.simplify(x)
            if not z.is_bv_value(x):
                if op == "cvt.rzi.u32.f32":
                    for seed in self.seeds:
                        vals = [
                            z.simplify(z.substitute(x, (seed, z.BitVecVal(d, 32))))
                            for d in (0, 1, 2)
                        ]
                        if all(z.is_bv_value(v) for v in vals):
                            floats = [
                                struct.unpack("<f", struct.pack("<I", v.as_long()))[0]
                                for v in vals
                            ]
                            assert all(0 <= v < 2**32 for v in floats)
                            return z.If(
                                seed == 0,
                                z.BitVecVal(int(floats[0]), 32),
                                z.If(
                                    seed == 1,
                                    z.BitVecVal(int(floats[1]), 32),
                                    z.BitVecVal(int(floats[2]), 32),
                                ),
                            )
                return self.fresh(r)
            raw = x.as_long()
            if op == "cvt.rn.f32.u64":
                assert 0 < raw < 1 << 24
                return z.BitVecVal(float_bits(raw), 32)
            f = struct.unpack("<f", struct.pack("<I", raw))[0]
            if op == "rcp.approx.ftz.f32":
                seed = self.fresh(r)
                self.seeds.append(seed)
                self.limits.append(z.ULE(seed, 2))
                return float_bits(1 / f) - 1 + seed
            assert 0 <= f < 2 ** width(r)
            return z.BitVecVal(int(f), width(r))
        if base == "abs":
            return z.If(x < 0, -x, x)
        if base == "mov":
            return x
        if op == "cvt.rn.f32.s32":
            # Positive signed integers round into [1, 2^31].
            v = self.fresh(r)
            self.limits.append(
                z.Implies(x > 0, z.And(z.UGE(v, 0x3F800000), z.ULE(v, 0x4F000000)))
            )
            return v
        if self.name == "p39" and op in {
            "rcp.approx.ftz.f32",
            "max.f32",
            "fma.rn.f32",
            "add.f32",
        }:
            # Magnitude envelopes for reciprocal refinement. Allow very
            # loose rounding error. No relation outside the finite ranges.
            v = self.fresh(r)

            def bound(word, power):
                return z.ULE(word & 0x7FFFFFFF, (127 + power) << 23)

            if op == "rcp.approx.ftz.f32":
                normal = z.And(z.UGE(x, (127 - 26) << 23), z.ULE(x, (127 + 26) << 23))
                self.limits.append(z.Implies(normal, bound(v, 27)))
            if op == "fma.rn.f32":
                for a, b, c in ((27, 26, 0), (27, 57, 27)):
                    premise = z.And(*(bound(w, k) for w, k in zip(values, (a, b, c))))
                    self.limits.append(z.Implies(premise, bound(v, max(a + b, c) + 2)))
            if op == "add.f32":
                self.limits.append(
                    z.Implies(z.And(bound(x, 55), bound(values[1], 55)), bound(v, 57))
                )
            if op == "max.f32":
                self.limits.append(
                    z.Implies(
                        z.And(bound(x, 86), values[1] == 0x3F800000),
                        z.And(bound(v, 86), z.UGE(v, 0x3F800000), v >= 0),
                    )
                )
            return v
        if op == "setp.geu.f32":
            # Ordered bit representations for nonnegative floats, incl.
            # an unordered left operand against a finite positive constant.
            y = values[1]
            return z.If(
                z.And(x >= 0, y > 0, z.ULE(y, 0x7F7FFFFF)), z.UGE(x, y), self.fresh(r)
            )
        if op == "add.f32":
            # A nonnegative finite FP32 variance plus 1e-5 cannot
            # round to infinity, even at the largest finite input.
            v = self.fresh(r)
            if (
                args[1].startswith("%")
                and z.is_bv_value(values[1])
                and values[1].as_long() == 925353388
            ):
                self.limits.append(
                    z.Implies(
                        z.ULE(x, 0x7F7FFFFF),
                        z.And(z.UGE(v, 925353388), z.ULE(v, 0x7F7FFFFF)),
                    )
                )
            return v
        if base == "cvt":
            out = resize(x, width(r))
            if x.get_id() in self.terms:
                self.terms[out.get_id()] = self.terms[x.get_id()]
                self.keep.append(out)
            return out
        if base == "not":
            return z.Not(x) if z.is_bool(x) else ~x
        if base == "neg":
            return -x
        y = values[1]
        if base in ("mul", "mad"):
            if (
                self.name in ("p56", "p122")
                and op == "mul.wide.u32"
                and 12 in self.params
                and y.eq(z.If(self.params[12] < 0, -self.params[12], self.params[12]))
            ):
                # hi32(a*b) <= min(a,b), even if the approximate
                # reciprocal used for a quotient is completely unknown.
                v = self.fresh("%d")
                high = z.Extract(63, 32, v)
                self.limits.extend([z.ULE(high, x), z.ULE(high, y)])
                return v
            prod = self.product(x, y, 64 if ".wide." in op else bits, signed)
            return prod if base == "mul" or args[2] == "0" else prod + values[2]
        if base == "selp":
            return z.If(values[2], x, y)
        if base == "and":
            return x & y
        if base == "or":
            return x | y
        if base == "xor":
            return x ^ y
        if base == "add":
            return x if args[1] == "0" else x + y
        if base == "sub":
            return x - y
        if base == "shr":
            return x >> resize(y, bits) if signed else z.LShR(x, resize(y, bits))
        if base == "shl":
            return x << resize(y, bits)
        if base == "setp":
            # Adding grid index and grid size cannot overflow a u32 here.
            if (
                op == "setp.lt.u32"
                and x.eq(self.launch["%ctaid.x"] + self.launch["%nctaid.x"])
                and y.eq(self.launch["%ctaid.x"])
            ):
                return z.BoolVal(False)
            cmp = op.split(".")[1]
            if cmp == "eq":
                return x == y
            if cmp == "ne":
                return x != y
            if cmp in ("gt", "ge"):
                x, y = y, x
            if cmp in ("ge", "le"):
                return x <= y if signed else z.ULE(x, y)
            return x < y if signed else z.ULT(x, y)
        raise ValueError(op)

    def taken(self, j):
        token = self.graph.lines[j].split()[0]
        pred = self.value(j, token.lstrip("@!"))
        return z.Not(pred) if token.startswith("@!") else pred

    def check(self, branch):
        enter = z.Not(self.taken(branch))
        return self.prove(branch, enter)

    def prove(self, branch, enter, edge=None):
        g = self.graph
        # Include only mandatory incoming conditional edges.
        path = []
        b = g.owner[branch]
        if edge is not None and g.lines[branch].startswith("@"):
            to = g.lines.index(g.lines[branch].split()[-1][:-1] + ":")
            if to != branch + 1:
                path.append(
                    self.taken(branch) if to == edge else z.Not(self.taken(branch))
                )
        while b not in self.cuts and len(g.pred[b]) == 1:
            (parent,) = g.pred[b]
            if parent >= b:
                break
            j = g.last[parent]
            line = g.lines[j]
            if line.startswith("@"):
                to = g.lines.index(line.split()[-1][:-1] + ":")
                if to != j + 1:
                    path.append(self.taken(j) if to == b else z.Not(self.taken(j)))
            b = parent
        # At a join we can still use a mandatory early exit in this
        # iteration. Never carry a path condition across a loop boundary.
        if self.name == "p104":
            todo = [g.owner[branch]]
            seen = set()
            exits = set()
            while todo:
                h = todo.pop()
                if h in seen:
                    continue
                seen.add(h)
                if h in self.cuts or not g.pred[h]:
                    exits.add(None)
                    continue
                for parent in g.pred[h]:
                    j = g.last[parent]
                    if parent >= h:
                        exits.add(None)
                    elif (
                        g.lines[j].startswith("@")
                        and g.lines[j].endswith(" bra done;")
                        and h == j + 1
                        and g.lines[h] != "done:"
                    ):
                        exits.add(j)
                    else:
                        todo.append(parent)
            if len(exits) == 1 and None not in exits:
                path.append(z.Not(self.taken(exits.pop())))
        solver = z.SolverFor("QF_BV")
        solver.set(timeout=30000)
        if self.shape:
            self.limits.append(self.stride == self.shape[4])
            self.limits.append(self.launch["%ntid.x"] == 64)
            enter = z.simplify(enter)

        solver.add(*self.limits, *path)
        outcome = solver.check(enter)
        if outcome == z.unknown:
            raise RuntimeError((self.name, branch, solver.reason_unknown()))
        if outcome != z.unsat:
            return False
        # A vacuous implication is valid for an infeasible loop edge.
        # A guard additionally requires a consistent path to the branch.
        if edge is not None:
            return True
        outcome = solver.check()
        if outcome == z.unknown:
            raise RuntimeError(solver.reason_unknown())
        return outcome == z.sat


OPS = set(
    """cvt.rn.f32.u64 cvt.rzi.u64.f32 cvt.rzi.u32.f32 abs.s32 rcp.approx.ftz.f32 max.f32 fma.rn.f32 setp.geu.f32 cvt.rn.f32.s32 add.f32 mov.u32 mov.pred mov.b32 cvt.u32.u64 cvt.u64.u32 mul.wide.s32 mul.wide.u32
mul.lo.u32 mad.lo.u32 mad.lo.s32 not.b32 not.pred neg.s32 selp.u32 and.pred or.pred
or.b32 xor.b32 and.b32 or.b64 add.u32 add.u64 add.s64 sub.u32 shr.s32 shr.u32
shr.u64 shl.b32 shl.b64""".split()
)
OPS.update(
    f"setp.{cmp}.{typ}"
    for cmp in ("eq", "ne", "lt", "le", "gt", "ge")
    for typ in ("u32", "s32", "u64", "s64")
)


# Loop headers in the pinned translator output. These are proof obligations,
# not extra assumptions. Check entry, every backedge and intervening joins.
# (index low/high, stride low/high, total low/high, optional tail counter pair).
INVARIANTS = {
    "p56": {"block861": ("correlation",)},
    "p122": {"block352": ("correlation2",)},
    "p87": {"block37": ("cache",)},
    "p104": {"block144": ("count",)},
    "p78": {
        "block161": (20, 23, 262, 270, None, 268, 22, 30),
        "block564": (20, 23, 262, 270, None, 268),
    },
    "p102": {k: (0, 11, 264, 267, 270, 269) for k in ("block44", "block576")},
    "p169": {
        "block" + str(k): (14, 9, 8, None, 260, 264, *tail)
        for k, tail in [
            (137, (17, 16)),
            (285, ()),
            (851, (17, 16)),
            (999, ()),
            (1560, (17, 16)),
            (1707, ()),
        ]
    },
    "r37": {
        "block130": (7, 5, 2, None, 260, 262, 9, 10),
        "block272": (7, 5, 2, None, 260, 262),
    },
    "p129": {
        "block142": (13, 8, 4, 9, 262, 264, 14, 16),
        "block273": (13, 8, 4, 9, 262, 264),
    },
}


def invariant(at, rules, shape):
    if rules == ("correlation2",):
        return [z.ULE(at(6), LIMIT), at(7) == 0, z.ULE(at(11), LIMIT + 2)]
    if rules == ("correlation",):
        return [z.ULE(at(26), LIMIT), at(29) == 0, at(38) == 0]
    if rules == ("cache",):
        return [
            z.ULE(at(0), LIMIT),
            at(2) == 2 * at(0),
            z.ULT(at(3), at(2)),
            at(7) == 0,
            at(10) == 0,
            at(12) == 0,
        ]
    if rules == ("count",):
        return [
            z.ULE(at(320), 65536),
            z.ULE(at(11), 65536),
            at(11) + at(320) == 65536,
            at(13) == 0,
            at(265) == 0,
            z.ULE(at(2), LIMIT),
        ]
    lo, hi, stride, upper, total, high, *tail = rules
    bound = max(shape[3:]) if shape else LIMIT
    facts = [at(hi) == 0, z.ULE(at(stride), bound), at(high) == 0]
    if total is not None:
        facts.append(z.ULE(at(total), LIMIT))
    if lo == 0 and hi == 11:
        facts.extend([at(274) == 0, at(261) == 0, at(268) == 0])
    if upper is not None:
        facts.append(at(upper) == 0)
    if tail:
        n = at(tail[0])
        facts.extend(
            [z.UGE(n, 1), z.ULE(n, 3), at(tail[1]) == 0, z.ULE(at(lo), (5 - n) * bound)]
        )
    else:
        facts.append(z.ULE(at(lo), 5 * bound))
    return facts


def float_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def constants(label, shape):
    s, n, h, _, stride = shape
    registers = {
        262: stride,
        264: s * n * h,
        260: s * h,
        261: 0,
        277: 0,
        276: 0,
    }
    if label == "block161":
        registers.update({14: s * n * h, 32: 0})
    return registers


def validate(graph, name, shape=None):
    if name in INVARIANTS:
        solver = z.SolverFor("QF_BV")
        solver.add(*Check(graph, name, shape).limits)
        if solver.check() != z.sat:
            return False
    for label, rules in INVARIANTS.get(name, {}).items():
        head = graph.lines.index(label + ":")
        assert head != graph.start and graph.pred[head]
        for parent in sorted(graph.pred[head]):
            j = graph.last[parent]
            check = Check(graph, name, shape)

            def at(reg):
                key = "%r" + str(reg)
                if graph.defs.get(j) == key:
                    return check.instruction(j, key)
                return check.value(j, key)

            facts = invariant(at, rules, shape)
            if shape:
                facts.extend(at(k) == v for k, v in constants(label, shape).items())
            if rules == ("count",) and parent >= head:
                # An iteration of this single loop must pass the fuel check.
                assert graph.lines[head + 1 : head + 7] == [
                    "setp.eq.u32 %p7, %r320, 0;",
                    "@!%p7 bra enter144;",
                    "trap;",
                    "bra done;",
                    "enter144:",
                    "sub.u32 %r320, %r320, 1;",
                ]
                assert graph.pred[head + 5] == {head}
                check.limits.append(check.cuts[head]["%r320"] != 0)
            if not check.prove(j, z.Not(z.And(*facts)), edge=head):
                return False
    return True


def live_graph(lines):
    g = ReturnSlice("\n".join(lines))
    # Ignore dead blocks which no longer have a path from entry.
    reachable = {g.start}
    while True:
        size = len(reachable)
        reachable.update(b for b, ps in g.pred.items() if ps & reachable)
        if size == len(reachable):
            break
    for parents in g.pred.values():
        parents.intersection_update(reachable)
    return g, reachable


def exclude(ir, pcs, name, shape=None):
    """Rebuild after each discharged edge. Never edit the original PTX."""
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    positions = layout(ir)
    lines = ir.splitlines()
    labels = {s[:-1]: i for i, s in enumerate(lines) if s.endswith(":")}
    exclude = []
    if not validate(ReturnSlice(ir), name, shape):
        raise ValueError(f"unproved loop invariant for {name}")
    while True:
        g, reachable = live_graph(lines)
        changed = False
        for c in pcs:
            if c in exclude:
                continue
            j, k = positions[c]
            # No path may bypass the skip branch and enter the helper.
            stop = labels[lines[j].split()[-1][:-1]]
            assert j < k < stop
            if any(
                not j < g.last[parent] < stop
                for block, parents in g.pred.items()
                if j < block < stop
                for parent in parents
                if g.last[parent] != j
            ):
                continue
            if g.owner[j] in reachable and Check(g, name, shape).check(j):
                exclude.append(c)
                # Rebuild the CFG after eliminating only this impossible edge.
                lines[j] = lines[j].split(" ", 1)[1]
                changed = True
                break
        if not changed:
            return exclude


# The ten remainder guards require concrete reciprocal seeds. The other
# six transpose sites have a separate proof with symbolic dimensions.
REMAINDERS = {2336, 3056, 4976, 5584, 7280, 7888, 9584, 10192, 11888, 12496}


def check_launch(name, trial):
    args = trial["args"]
    dims = trial["grid"] + trial["block"]
    assert all(type(d) is int and d > 0 for d in dims) and prod(dims) <= LIMIT
    for group in EXTENTS[name]:
        assert all(type(args[k]) is int and args[k] > 0 for k in group)
        assert prod(args[k] for k in group) <= LIMIT
    if name == "p104":
        assert trial["block"] == [128]
    if name == "p142":
        assert args[2] * args[4] > 1
    if name == "p39":
        assert all(2**-26 <= args[k] <= 2**26 for k in (12, 13))
    if name == "r42":
        assert args[4] >= 4 and 0 < args[6] < 2**31
    if name in ("p56", "p122"):
        assert 0 <= args[12] <= LIMIT and 1 <= args[14] <= LIMIT
    if name == "p78":
        assert trial["block"] == [64] and len(trial["grid"]) == 1
        assert args[6] % prod(args[3:6]) == 0 and prod(args[3:6]) < 1 << 24
        return (*args[3:7], prod(dims))


def controls(name, ir):
    if name != "p169":
        return []
    checked = []
    for old in ("0", "%r469"):
        original = f"mov.u32 %r9, {old};"
        assert ir.count(original) == 1
        broken = ir.replace(original, "mov.u32 %r9, 1;")
        assert not validate(ReturnSlice(broken), name)
        checked.append(original)
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    hits, unseen = audit("2.14.0")
    assert (hits, unseen) == audit("2.9.1")
    results = []
    for r in json.loads((ROOT / "panel-2.14.0.json").read_bytes())["rows"]:
        p, i = r["panel"], r["id"]
        name = p[0] + str(i)
        shapes = [check_launch(name, t) for t in r["launches"]]
        raw = Path(f".cache/binary/{p}/{i}.cubin").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == r["sha256"]
        ir = sass.translate(raw)
        assert list(layout(ir)) == offsets(raw)
        sites = [item["continuation"] for item in r["guards"]]
        symbolic = [c for c in sites if name != "p78" or c not in REMAINDERS]
        proven = exclude(ir, symbolic, name)
        cases = []
        if name == "p78":
            extra = json.loads((ROOT / "transpose-2.14.0.json").read_bytes())
            assert extra["sha256"] == r["sha256"]
            shapes.extend(check_launch(name, t) for t in extra["launches"])
            for shape in shapes:
                fixed = exclude(ir, sites, name, shape)
                cases.append(dict(shape=shape, excluded=fixed))
        reachable = sorted(c for panel, k, c in hits if (panel, k) == (p, i))
        if name not in ("p56", "p122"):
            reachable = []
        if reachable:
            positions = layout(ir)
            lines = ir.splitlines()
            for pc in proven:
                j = positions[pc][0]
                lines[j] = lines[j].split(" ", 1)[1]
            graph, blocks = live_graph(lines)
            for c in reachable:
                # Constrain to the displacement-one witness to reduce SAT
                # search time. Only the proof run above may remove edges.
                check = Check(graph, name)
                for k, v in {
                    0: 0,
                    2: 2,
                    3: 5,
                    4: 6,
                    6: 9,
                    7: 3,
                    8: 4,
                    10: 0,
                    11: 1,
                    12: 1,
                    13: 1,
                    14: 1,
                }.items():
                    check.params[k] = z.BitVecVal(v, 64 if k < 10 else 32)
                check.limits.extend(
                    [
                        check.block == 0,
                        check.stride == 64,
                        check.launch["%ctaid.x"] == 0,
                        check.launch["%ntid.x"] == 64,
                        check.launch["%nctaid.x"] == 1,
                    ]
                )
                branch, _ = positions[c]
                assert graph.owner[branch] in blocks and not check.check(branch)
        if set(proven) != set(symbolic) or any(
            set(x["excluded"]) != set(sites) for x in cases
        ):
            raise ValueError(f"{name} failed the saved proof obligations")
        print(name, len(proven), len(cases), flush=True)
        results.append(
            dict(
                panel=p,
                id=i,
                sha256=r["sha256"],
                ir_sha256=hashlib.sha256(ir.encode()).hexdigest(),
                extents=EXTENTS[name],
                headers=list(INVARIANTS.get(name, {})),
                excluded=proven,
                fixed=cases,
                reachable_controls=reachable,
                rejected_mutations=controls(name, ir),
            )
        )
    args.output.write_text(
        json.dumps(dict(z3=z.get_version_string(), limit=LIMIT, rows=results), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
