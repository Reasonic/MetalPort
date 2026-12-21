"""Adversarial checks for the optional, offline U17.2 solver."""

import unittest
from unittest.mock import patch

from benchmarks.field.return_slice import ReturnSlice

try:
    import z3
except ImportError:
    z3 = None

if z3:
    from benchmarks.field import return_bounds as bounds


HIGH = """{
ld.param.u64 %d1, [arg3];
shr.u64 %d2, %d1, 32;
cvt.u32.u64 %r0, %d2;
setp.ne.u32 %p0, %r0, 0;
@!%p0 bra skip;
trap;
skip:
ret;
}"""

LOOP = """{
mov.u32 %r1, 0;
mov.u32 %r2, 0;
mov.u32 %r3, 0;
mov.u32 %r4, 1;
mov.u32 %r5, 0;
head:
add.u32 %r1, %r1, 0;
mov.u32 %r2, 0;
ld.global.u32 %r0, [%d1];
setp.ne.u32 %p0, %r0, 0;
@%p0 bra head;
ret;
}"""


@unittest.skipUnless(z3, "optional z3-solver is required")
class ReturnBoundsTests(unittest.TestCase):
    def test_parameter_needs_a_bound(self):
        g = ReturnSlice(HIGH)
        self.assertTrue(bounds.Check(g, "p8").check(5))
        self.assertFalse(bounds.Check(g, "unknown").check(5))
        with patch.object(bounds, "LIMIT", 1 << 32):
            # A 64-bit parameter may now have a nonzero upper word.
            self.assertFalse(bounds.Check(g, "p8").check(5))

    def test_reversed_branch_or_unknown_load(self):
        for text in (
            HIGH.replace("@!", "@"),
            HIGH.replace("ld.param.u64 %d1, [arg3]", "ld.global.u64 %d1, [%d0]"),
        ):
            self.assertFalse(bounds.Check(ReturnSlice(text), "p8").check(5))

    def test_unsatisfiable_context_is_not_a_proof(self):
        check = bounds.Check(ReturnSlice(HIGH), "p8")
        check.limits.append(False)
        self.assertFalse(check.check(5))

    def test_unknown_join_arm(self):
        src = HIGH.replace(
            "setp.ne.u32 %p0",
            """setp.ne.u32 %p1, %r1, 0;
@%p1 bra join;
mov.u32 %r0, 1;
join:
setp.ne.u32 %p0""",
        )
        self.assertFalse(bounds.Check(ReturnSlice(src), "p8").check(9))

    def test_loop_needs_both_entry_and_backedge(self):
        with patch.dict(bounds.INVARIANTS, {"test": {"head": (1, 2, 3, None, 4, 5)}}):
            self.assertTrue(bounds.validate(ReturnSlice(LOOP), "test"))
            for index in (2, 8):
                lines = LOOP.splitlines()
                lines[index] = "mov.u32 %r2, 1;"
                self.assertFalse(bounds.validate(ReturnSlice("\n".join(lines)), "test"))

    def test_launch_contract(self):
        launch = dict(block=[128], grid=[1], args=[None] * 4 + [2, 3, 4])
        bounds.check_launch("p104", launch)
        for changes in (
            dict(block=[64]),
            dict(grid=[1 << 26]),
            dict(args=[None] * 4 + [1, 0, 1]),
            dict(args=[None] * 4 + [1 << 25, 3, 1]),
        ):
            with self.assertRaises(AssertionError):
                bounds.check_launch("p104", launch | changes)

    def test_loop_or_join_must_not_bypass_guard(self):
        source = """{
setp.ne.u32 %p1, %r4, 0;
@%p1 bra inside;
mov.u32 %r0, 0;
setp.ne.u32 %p0, %r0, 0;
@!%p0 bra block90;
inside:
setp.eq.u32 %p2, %r8, 160;
setp.eq.u32 %p3, %r9, 0;
and.pred %p4, %p2, %p3;
@%p4 bra resume10;
trap;
bra done;
resume10:
block90:
done:
ret;
}"""
        self.assertEqual(bounds.exclude(source, [160], "generic"), [])
        direct = source.replace("@%p1 bra inside;", "mov.u32 %r4, 0;")
        self.assertEqual(bounds.exclude(direct, [160], "generic"), [160])
