"""Connect the exhaustive reciprocal envelope to primary 78's ten guard sites.

All equalities are checked against the *translated* instructions. Unknown
operands, unsupported operations and new paths fail closed. No runtime hooks.
"""

import argparse
import hashlib
import json
from pathlib import Path

import z3 as z

from .return_bounds import (
    LIMIT,
    REMAINDERS,
    ROOT,
    Check,
    exclude,
    layout,
    live_graph,
    sass,
)
from .return_reciprocals import BIAS, PROBE, WORD, sweep
from .sm89_continuations import offsets


def word(x):
    return z.BitVecVal(x, 32)


def wide(x):
    return z.ZeroExt(32, x)


def hi(x):
    return z.Extract(63, 32, x)


def lo(x):
    return z.Extract(31, 0, x)


def nonnegative(name):
    return z.ZeroExt(1, z.BitVec(name, 31))


def same(x, y):
    # Compare normalized expressions with no sampling or timeout acceptance.
    a, b = (z.simplify(v, som=True, sort_sums=True) for v in (x, y))
    while a.decl().eq(b.decl()) and a.num_args() == b.num_args():
        changes = [(c, d) for c, d in zip(a.children(), b.children()) if not c.eq(d)]
        if not changes:
            break
        a, b = changes[0]
    if not a.eq(b):
        raise ValueError(f"unexpected expression: {str(a)[:230]} vs {str(b)[:230]}")


class Segment(Check):
    """Straight-line execution between the skip targets of adjacent helpers."""

    def __init__(self, graph):
        super().__init__(graph, "segment")
        self.reg = {}
        self.dims = {k: nonnegative(f"arg{k}") for k in (3, 4, 5)}
        self.head = nonnegative("per_head")
        self.batch = nonnegative("per_batch")
        self.pair = nonnegative("heads_times_size")

    def value(self, i, r):
        return self.reg[r]

    def param(self, n, bits):
        assert bits == 32
        return self.dims[n]

    def product(self, x, y, bits, signed):
        # These exact positive products are bounded by the materialized
        # tensor, irrespective of which order the compiler uses.
        s, n, h = self.dims.values()
        for a, b, c in [
            (s, h, self.head),
            (h, n, self.pair),
            (self.pair, s, self.batch),
            (self.head, n, self.batch),
        ]:
            if (
                z.simplify(x).eq(z.simplify(a)) and z.simplify(y).eq(z.simplify(b))
            ) or (z.simplify(x).eq(z.simplify(b)) and z.simplify(y).eq(z.simplify(a))):
                return wide(c) if bits == 64 else c
        return super().product(x, y, bits, signed)

    def step(self, i):
        dst = self.graph.defs[i]
        x = self.instruction(i, dst)
        assert self.unknown == 0, self.graph.lines[i]
        self.reg[dst] = x

    def straight(self, start, end):
        for j in range(start, end):
            self.step(j)

    def setup(self):
        g = self.graph
        assert g.lines[500] == "block123:" and g.lines[541] == "@!%p0 bra block560;"
        assert g.pred[542] == {500} and g.lines[596] == "block161:"

        # Only instructions contributing to the dimension registers.
        def load(i, r):
            for k in range(i - 1, 500, -1):
                if g.defs.get(k) == r:
                    args = {src: load(k, src) for src in g.uses.get(k, ())}
                    self.reg.update(args)
                    self.step(k)
                    return self.reg[r]
            raise ValueError(r)

        bindings = {
            260: self.head,
            261: word(0),
            264: self.batch,
            268: word(0),
            276: word(0),
            277: word(0),
            14: self.batch,
            32: word(0),
        }
        for k, v in bindings.items():
            end = 596 if k in (14, 32) else 541
            r = "%r" + str(k)
            same(load(end, r), v)
            assert all(
                g.defs.get(j) != r
                for j in range(end, 2100 if end == 596 else len(g.lines))
            )
        # No other path into either loop may bypass the setup.
        assert all(
            parent >= 500
            for b, parents in g.pred.items()
            if 500 < b < g.lines.index("done:")
            for parent in parents
        )
        assert all(
            parent >= 542
            for b, parents in g.pred.items()
            if 542 < b < 2100
            for parent in parents
        )
        self.reg = {"%r" + str(k): v for k, v in bindings.items()}

    def seed(self, start, d):
        # Model the conversions by uninterpreted functions until checking the
        # entire operand tree. The sweep independently evaluates this tree.
        g = self.graph
        u, v = z.BitVecSort(32), z.BitVecSort(64)
        f = z.Function("rn", v, u)
        trunc = z.Function("trunc", u, v)
        recip = z.Function("rcp", u, u)
        ops = {
            "cvt.rn.f32.u64": f,
            "cvt.rzi.u64.f32": trunc,
            "rcp.approx.ftz.f32": recip,
        }
        for i in range(start, start + 32):
            op = g.lines[i].split()[0]
            if op in ops or op == "cvt.rzi.u32.f32":
                (source,) = g.uses[i]
                x = self.reg[source]
                if op == "cvt.rzi.u32.f32":
                    a = f(wide(d))
                    too_large = z.UGE(a, 1602224128)
                    down = z.ULT(trunc(z.If(too_large, word(0), a)), wide(d))
                    up = z.If(too_large, a, a + z.If(down, word(1), word(0)))
                    same(x, recip(up) + BIAS)
                    m = z.BitVec(f"seed_{i}", 32)
                    self.reg[g.defs[i]] = m
                    return i + 1, m
                self.reg[g.defs[i]] = ops[op](x)
            else:
                self.step(i)
        raise ValueError("missing reciprocal seed")

    def division(self, start, stop, x, d, qreg):
        """Compare each correction path with two exact unsigned subtractions."""
        g = self.graph
        j, m = self.seed(start, d)
        refined = hi(wide(m) * wide((-m) * d) + (wide(m) << 32))
        estimate = hi(wide(refined) * wide(x))
        saved = self.reg.copy()
        finals = []
        for corrections in range(4):
            self.reg = saved.copy()
            pos = j
            rem = (-estimate) * d + x
            q = estimate
            for turn in range(3):
                branch = g.last[g.owner[pos]]
                self.straight(pos, branch)
                pred = self.taken(branch)
                target = g.lines.index(g.lines[branch].split()[-1][:-1] + ":")
                assert g.pred[target] == {g.owner[branch], branch + 1}
                assert g.pred[branch + 1] == {g.owner[branch]}
                assert g.last[branch + 1] == target - 1
                if turn < 2:
                    same(pred, z.Not(z.UGE(rem, d)))
                    if corrections & (1 << turn):
                        self.straight(branch + 1, target)
                        q = q + 1
                        rem = rem - d
                else:
                    same(pred, d != 0)
                pos = target + 1
            assert pos < stop and g.last[target] == stop
            same(self.reg[qreg], q)
            finals.append(self.reg)
        # Carry forward only definitions identical across the four arms.
        self.reg = {
            k: v
            for k, v in finals[0].items()
            if all(k in a and a[k].eq(v) for a in finals)
        }
        quotient = nonnegative(f"q{start}")
        self.reg[qreg] = quotient
        self.straight(pos, stop)
        return quotient


def negative_high(x):
    # x is nonnegative signed 32-bit. The upper word of -x is -1 except at zero.
    return ~(x >> 31) + z.If(z.UGE(word(0), x), word(1), word(0))


def subtract(x, q, d, reverse=False):
    # Return the actual two limbs of x-q*d modulo 2**64, with 0<=x<2**31.
    if reverse:
        q, d = d, q
    w = wide(-q) * wide(d) + wide(x)
    return lo(w), hi(w) + negative_high(q) * d


def check_pair(g, entry, positions, triple, copy):
    start_pc, first, second = triple
    labels = {s[:-1]: i for i, s in enumerate(g.lines) if s.endswith(":")}

    def skip(pc):
        j, _ = positions[pc]
        return labels[g.lines[j].split()[-1][:-1]]

    a = Segment(g)
    a.setup()
    # The six symbolic bounds already prove a zero high word. Additionally
    # require a nonnegative *signed* low word on entry to the fast path.
    xreg = "%r20" if copy < 2 else "%r12"
    highreg = "%r23" if copy < 2 else "%r13"
    check = Check(entry, "p78")
    j = positions[start_pc][0]
    x0 = check.value(j, xreg)
    h0 = check.value(j, highreg)
    assert check.prove(j, z.Or(x0 < 0, h0 != 0))
    x = nonnegative("index")
    a.reg.update({xreg: x, highreg: word(0)})
    q1, q2, low = [
        ("%r26", "%r28", "%r10"),
        ("%r14", "%r16", "%r12"),
        ("%r16", "%r18", "%r14"),
    ][min(copy, 2)]
    b = positions[first][0]
    c = positions[second][0]
    begin = skip(start_pc)
    middle = skip(first)
    # Check incoming edges to the fast paths independently of helper guards.
    for start, end in [(begin, b), (middle, c)]:
        assert g.pred[start] == {
            g.owner[positions[start_pc if start == begin else first][0]]
        }
        assert all(
            start <= parent <= end
            for node, ps in g.pred.items()
            if start < node <= end
            for parent in ps
        )
    batch = a.division(begin + 1, b, x, a.batch, q1)
    rem, upper = subtract(x, batch, a.batch, reverse=copy == 0)
    same(a.reg[low], rem)
    same(a.taken(b), z.Not(upper != 0))
    # The first subtraction's carry is now proved zero. For the unrolled
    # variants it is used as an input to the next two-word subtraction.
    if copy:
        same(a.reg["%r11"], upper)
        a.reg["%r11"] = word(0)
    rem = nonnegative("remainder")
    a.reg[low] = rem
    head = a.division(middle + 1, c, rem, a.head, q2)
    if copy:
        _, upper = subtract(rem, head, a.head)
    else:
        # Tail iteration computes x + (-head-batch*num_heads)*per_head.
        n = a.dims[4]
        tmp = wide(batch) * wide(-n) + z.Concat(negative_high(head), -head)
        coeff_hi = hi(tmp) + batch * negative_high(n)
        upper = hi(wide(lo(tmp)) * wide(a.head) + wide(x)) + coeff_hi * a.head
    same(a.taken(c), z.Not(upper != 0))


def check_ir(ir):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    positions = layout(ir)
    order = list(positions)
    assert len(order) == 16
    # The first entry (496) precedes all five triples.
    wide_sites = [order[0], *order[1::3]]
    assert set(order) - set(wide_sites) == REMAINDERS
    assert exclude(ir, wide_sites, "p78") == wide_sites
    lines = ir.splitlines()
    for pc in wide_sites:
        j, _ = positions[pc]
        lines[j] = lines[j].split(" ", 1)[1]
    # Check shape definitions and incoming control flow before considering
    # any of the remaining ten sites. The five pairs are checked in order.
    Segment(live_graph(lines)[0]).setup()
    for copy, start in enumerate(range(1, 16, 3)):
        triple = order[start : start + 3]
        g, _ = live_graph(lines)
        for pc in triple[1:]:
            j, _ = positions[pc]
            stop = lines.index(lines[j].split()[-1][:-1] + ":")
            assert not any(
                not j <= g.last[parent] < stop
                for b, ps in g.pred.items()
                if j < b < stop
                for parent in ps
            )
        entry = g
        original = lines.copy()
        for pc in triple[1:]:
            j, _ = positions[pc]
            lines[j] = lines[j].split(" ", 1)[1]
        # Check the fallthrough-free paths in order. The first guard only
        # depends on the entry graph. Use the first result before examining
        # the second fast path. Retain the actual conditional instructions.
        g, _ = live_graph(lines)
        g.lines = original
        check_pair(g, entry, positions, triple, copy)
    return sorted(REMAINDERS)


def arithmetic():
    """Bridge exhaustive divisor checks to *all* nonnegative signed indices."""

    def require(facts, goal):
        s = z.SolverFor("QF_NRA")
        s.set(timeout=5000)
        s.add(*facts)
        assert s.check() == z.sat
        s.add(z.Not(goal))
        assert s.check() == z.unsat

    # e is the error in the fixed-point reciprocal, f is the low word
    # of m*x. Thus WORD*(x-estimate*d) == e*x + f*d.
    d, x, m, q, e, f = z.Reals("d x m q e f")
    rem = x - q * d
    assert z.is_true(
        z.simplify(WORD * rem == x * (WORD - m * d) + d * (m * x - q * WORD), som=True)
    )
    require(
        [
            d >= 1,
            d <= LIMIT,
            x >= 0,
            2 * x < WORD,
            e >= 0,
            e <= 2 * d,
            f >= 0,
            f < WORD,
        ],
        z.And(x * e + d * f >= 0, x * e + d * f < 2 * d * WORD),
    )
    # Both corrections are unsigned. The initial remainder fits in a
    # word, at most one subtraction is needed, and q cannot overflow.
    step = z.If(rem >= d, 1, 0)
    end = rem - step * d
    require(
        [d >= 1, d <= LIMIT, x >= 0, 2 * x < WORD, q >= 0, rem >= 0, rem < 2 * d],
        z.And(rem < WORD, end >= 0, end < d, q + step <= x, end == x - (q + step) * d),
    )
    # The scalar tail distributes the subtraction across two products.
    n, b, h = z.Reals("n b h")
    assert z.is_true(
        z.simplify(x - (b * n + h) * d == (x - b * (n * d)) - h * d, som=True)
    )
    # Each wide multiply-add computes (x+a*b) mod WORD^2. Splitting the
    # limbs and adding the high cross term preserves this identity.
    low, high = z.Reals("low high")
    assert z.is_true(
        z.simplify(
            x + (low + WORD * high) * d == x + low * d + WORD * (high * d), som=True
        )
    )
    a = nonnegative("a")
    solver = z.SolverFor("QF_BV")
    solver.add(z.Concat(negative_high(a), -a) != -wide(a))
    assert solver.check() == z.unsat


MUTATIONS = {
    "reciprocal bias": (
        "add.u32 %r451, %r0, 268435454;",
        "add.u32 %r451, %r0, 268435456;",
    ),
    "correction": ("add.u32 %r464, %r26, 1;", "add.u32 %r464, %r26, 0;"),
    "tail coefficient": (
        "mad.lo.u32 %r647, %r3, %r260, %r0;",
        "mad.lo.u32 %r647, %r3, %r260, 1;",
    ),
    "final high word": ("or.b32 %r2748, %r11, %r277;", "or.b32 %r2748, %r11, 1;"),
}


def verify_mutations(ir):
    rejected = []
    for name, (old, new) in MUTATIONS.items():
        assert ir.count(old) == 1
        try:
            check_ir(ir.replace(old, new))
        except ValueError as exc:
            if "unexpected expression" not in str(exc):
                raise
            rejected.append(name)
        else:
            raise AssertionError(name)
    return rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    row = next(
        r
        for r in json.loads((ROOT / "bounds.json").read_bytes())["rows"]
        if (r["panel"], r["id"]) == ("primary", 78)
    )
    raw = Path(".cache/binary/primary/78.cubin").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row["sha256"]
    ir = sass.translate(raw)
    assert hashlib.sha256(ir.encode()).hexdigest() == row["ir_sha256"]
    assert list(layout(ir)) == offsets(raw)
    envelope = sweep()
    assert envelope["limit"] == LIMIT
    for version in ("2.9.1", "2.14.0"):
        data = json.loads((ROOT / f"reciprocal-{version}.json").read_bytes())
        probe = data.pop("probe")
        assert data == envelope and probe["torch"] == version
        assert probe["source_sha256"] == hashlib.sha256(PROBE.encode()).hexdigest()
        assert probe["ulp_counts"] == [0, LIMIT, 0] and not probe["implicit_fallback"]
    arithmetic()
    proven = check_ir(ir)
    rejected = verify_mutations(ir)
    result = dict(
        z3=z.get_version_string(),
        sha256=row["sha256"],
        ir_sha256=row["ir_sha256"],
        excluded=proven,
        rejected_mutations=rejected,
        reciprocals=envelope,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"{len(proven)} symbolic remainder guards, {len(rejected)} rejected mutations"
    )


if __name__ == "__main__":
    main()
