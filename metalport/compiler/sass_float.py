"""SM89 floating-point and predicate instructions for inlined functions."""

from .ir import require
from .sass_integer import Integer


class Floating(Integer):
    def f(self, bits):
        return self.ins("mov.b32", bits, kind="f")

    def bits(self, value):
        return self.ins("mov.b32", value)

    def flush(self, bits):
        m = self.ins("and.b32", bits, 0x7FFFFFFF)
        tiny = self.ins("setp.lt.u32", m, 0x800000, kind="p")
        return self.ins("selp.u32", self.ins("and.b32", bits, 0x80000000), bits, tiny)

    def scaled(self, x, scale, bits):
        # Hardware may flush a subnormal multiplicand even though
        # multiplying it by a power of two yields a normal result.
        # Convert the fraction field exactly and adjust its exponent.
        exponent = (scale >> 23) - 127
        if scale & 0x7FFFFF or not 23 <= exponent <= 127:
            return bits
        ins = self.ins
        mag = ins("and.b32", x, 0x7FFFFFFF)
        frac = ins("and.b32", x, 0x7FFFFF)
        small = ins("setp.lt.u32", ins("sub.u32", mag, 1), 0x7FFFFF, kind="p")
        flt = self.bits(ins("cvt.rn.f32.u32", frac, kind="f"))
        result = ins("sub.u32", flt, (149 - exponent) << 23)
        signed = ins("or.b32", result, ins("and.b32", x, 0x80000000))
        return ins("selp.u32", signed, bits, small)

    def double(self, base):
        require(base == 255 or base % 2 == 0, "Unaligned SASS double operand")
        return self.pack(self.get(base), self.get(base + 1) if base != 255 else "0")

    def pack(self, lo, hi):
        # PTX requires register operands for vector moves.
        def reg(x):
            return x if str(x).startswith("%") else self.ins("mov.u32", x)

        return self.ins("mov.b64", "{" + reg(lo), reg(hi) + "}", kind="fd")

    def uniform_double(self, base):
        negative = base >> 31
        base &= 0x7FFFFFFF
        require(base % 2 == 0 and base < 62, "Invalid SASS uniform double")
        hi = self.uniform(base + 1)
        if negative:
            hi = self.ins("xor.b32", hi, 0x80000000)
        return self.pack(self.uniform(base), hi)

    def signed_double(self, base, negate):
        if not negate:
            return self.double(base)
        require(base == 255 or not base % 2)
        high = self.get(base + 1) if base != 255 else "0"
        return self.pack(self.get(base), self.ins("xor.b32", high, 0x80000000))

    def bank_double(self, raw):
        require(raw % 512 == 0, "Misaligned SASS double literal")
        return self.pack(self.constant(raw), self.constant(raw + 256))

    def put_double(self, dst, value):
        require(not dst % 2, "Unaligned SASS double result")
        self.put(dst, self.ins("mov.b64.low", value))
        self.put(dst + 1, self.ins("mov.b64.high", value))

    def decode(self, op, dst, src, imm, mod, condition):
        if super().decode(op, dst, src, imm, mod, condition):
            return True
        if condition != 7:
            return False
        ins, get, put = self.ins, self.get, self.put
        if op in (0x7C08, 0x7C09, 0x7C0B, 0x7C20, 0x7E21):
            require(mod & 0x8000000, "Missing uniform SASS flag")
            mod ^= 0x8000000
        flag = mod >> 17 & 7
        extra = mod & 255
        if op == 0x7306 and not src and mod == 0x1400 and imm & ~0x300000FF == 0:
            shifted = ins("shl.b32", get(imm & 255), 24 - 8 * (imm >> 28))
            signed = ins("shr.s32", shifted, 24)
            put(dst, self.bits(ins("cvt.rn.f32.s32", signed, kind="f")))
            return True
        if (
            op in (0x7306, 0x7312)
            and not src
            and mod == (0x101000 if op == 0x7306 else 0x101800)
        ):
            h = ins("cvt.u16.u32", get(imm), kind="h")
            if op == 0x7306:
                put(dst, self.bits(ins("cvt.rn.f32.u16", h, kind="f")))
            else:
                self.put_double(dst, ins("cvt.rn.f64.u16", h, kind="fd"))
        elif op == 0x7312 and not src and mod == 0x301C00:
            self.put_double(dst, ins("cvt.rn.f64.s64", self.pair(imm), kind="fd"))
        elif op == 0x7312 and not src and mod == 0x201C00:
            self.put_double(dst, ins("cvt.rn.f64.s32", get(imm), kind="fd"))
        elif op == 0x7311 and not src and mod == 0x30D100:
            put(dst, ins("cvt.rzi.s32.f64", self.double(imm)))
        elif op == 0x7C0A and mod == 0xB804000:
            test = ins(
                "setp.gt.f32", self.f(get(src)), self.f(self.uniform(imm)), kind="p"
            )
            put(dst, ins("selp.u32", 0x3F800000, 0, test))
        elif op == 0x720A and mod == 0x380D000:
            test = ins("setp.eq.f32", self.f(get(src)), self.f(get(imm)), kind="p")
            put(dst, ins("selp.u32", 0, 0x3F800000, test))
        elif op == 0x720A and mod in (0x3802000, 0x3803000, 0x3804000, 0x3806000):
            rel = {2: "eq", 3: "le", 4: "gt", 6: "ge"}[mod >> 12 & 7]
            test = ins(f"setp.{rel}.f32", self.f(get(src)), self.f(get(imm)), kind="p")
            put(dst, ins("selp.u32", 0x3F800000, 0, test))
        elif op == 0x7305 and not src and mod == 0x20F000:
            put(dst, ins("cvt.rzi.u32.f32", self.f(get(imm))))
        elif op == 0x722A and not dst and mod == 0x3F0E000:
            self.set_pred(
                0, ins("setp.geu.f64", self.double(src), self.double(imm), kind="p")
            )
        elif op == 0x722A and not dst and mod == 0x3F08000 and src == imm:
            mag = ins("and.b64", self.pair(src), 0x7FFFFFFFFFFFFFFF, kind="d")
            self.set_pred(0, ins("setp.gt.u64", mag, 0x7FF0000000000000, kind="p"))
        elif op in (0x7C28, 0x7E29) and mod == 0x8000000:
            self.put_double(
                dst,
                ins(
                    "mul.f64" if op == 0x7C28 else "add.f64",
                    self.double(src),
                    self.uniform_double(imm),
                    kind="fd",
                ),
            )
        elif op in (0x7C2B, 0x7E2B) and mod & ~0x9FF == 0x8000000:
            x = self.signed_double(src, mod & 256)
            y = self.uniform_double(imm)
            z = self.signed_double(extra, mod & 0x800)
            if op == 0x7E2B:
                y, z = z, y
            self.put_double(dst, ins("fma.rn.f64", x, y, z, kind="fd"))
        elif op == 0x7E2A and not dst and mod in (0xBF0E000, 0xBF06000):
            rel = "geu" if mod & 0x8000 else "ge"
            self.set_pred(
                0,
                ins(
                    f"setp.{rel}.f64",
                    self.double(src),
                    self.uniform_double(imm),
                    kind="p",
                ),
            )
        elif op == 0x762A and not dst and mod in (0x3F06000, 0x3F0E000):
            test = "geu" if mod & 0x8000 else "ge"
            self.set_pred(
                0,
                ins(
                    f"setp.{test}.f64",
                    self.double(src),
                    self.bank_double(imm),
                    kind="p",
                ),
            )
        elif op == 0x7229 and imm == 0 and mod & ~0x9FF == 0:
            x = self.signed_double(src, mod & 256)
            y = self.signed_double(extra, mod & 0x800)
            self.put_double(dst, ins("add.f64", x, y, kind="fd"))
        elif op in (0x7629, 0x7A28) and not mod:
            y = self.bank_double(imm)
            x = self.double(src)
            self.put_double(
                dst, ins("mul.f64" if op == 0x7A28 else "add.f64", x, y, kind="fd")
            )
        elif op == 0x7B07 and not src and mod == 0x205000:
            put(
                dst,
                self.bits(ins("cvt.rmi.f32.f32", self.f(self.constant(imm)), kind="f")),
            )
        elif op == 0x7308 and not src and mod == 0x1800:
            inv = ins("rcp.approx.ftz.f64", self.pack(0, get(imm)), kind="fd")
            put(dst, ins("mov.b64.high", inv))
        elif op == 0x742A and not dst and imm == 0x7FF00000 and mod == 0x3F0C200:
            # |x| > +inf or unordered holds exactly for NaNs.
            mag = ins("and.b64", self.pair(src), 0x7FFFFFFFFFFFFFFF, kind="d")
            self.set_pred(0, ins("setp.gt.u64", mag, 0x7FF0000000000000, kind="p"))
        elif op == 0x782B and mod & ~0x9FF == 0:
            x = self.signed_double(src, mod & 256)
            self.put_double(
                dst,
                ins(
                    "fma.rn.f64",
                    x,
                    self.pack(0, imm),
                    self.signed_double(extra, mod & 0x800),
                    kind="fd",
                ),
            )
        elif op in (0x722B, 0x742B, 0x762B, 0x7A2B) and mod & ~0x9FF == 0:
            x = self.signed_double(src, mod & 256)
            if op in (0x762B, 0x742B):
                y = self.signed_double(extra, mod & 0x800)
                z = self.bank_double(imm) if op == 0x762B else self.pack(0, imm)
            else:
                y = (
                    self.bank_double(imm)
                    if op == 0x7A2B
                    else self.signed_double(imm & 0x7FFFFFFF, imm >> 31)
                )
                z = self.signed_double(extra, mod & 0x800)
            self.put_double(dst, ins("fma.rn.f64", x, y, z, kind="fd"))
        elif op == 0x7310 and not src and mod == 0x201800:
            bits = get(imm & 0x7FFFFFFF)
            if imm >> 31:
                bits = ins("xor.b32", bits, 0x80000000)
            self.put_double(dst, ins("cvt.f64.f32", self.f(bits), kind="fd"))
        elif op == 0x7310 and not src and mod == 0x301000:
            put(dst, self.bits(ins("cvt.rn.f32.f64", self.double(imm), kind="f")))
        elif op == 0x7D12 and not src and mod == 0x8201C00:
            self.put_double(dst, ins("cvt.rn.f64.s32", self.uniform(imm), kind="fd"))
        elif not dst and (
            op in (0x762A, 0x722A)
            and mod in (0x3900000, 0x390F000)
            or op == 0x7E2A
            and mod in (0xB900000, 0xB90F000)
        ):
            # MIN/MAX selects the source of both halves. Compare bits
            # after the checked binary64 selection to preserve signed zero.
            # Nonfinite operands fail in mp_order64 before publication.
            x = self.double(src)
            y = (
                self.uniform_double(imm)
                if op == 0x7E2A
                else self.double(imm)
                if op == 0x722A
                else self.bank_double(imm)
            )
            value = ins("max.f64" if mod & 0xF000 else "min.f64", x, y, kind="fd")
            both = []
            for side in ("low", "high"):
                lhs = ins("mov.b64." + side, value)
                rhs = ins("mov.b64." + side, x)
                both.append(ins("setp.eq.u32", lhs, rhs, kind="p"))
            self.set_pred(0, ins("and.pred", *both, kind="p"))
            self.set_pred(1, ins("setp.ne.u32", 0, 0, kind="p"))
        elif op == 0x7228 and mod == 0x8000:
            self.put_double(
                dst, ins("mul.rp.f64", self.double(src), self.double(imm), kind="fd")
            )
        elif op in (0x7228, 0x7828, 0x7429) and mod in (0, 256):
            rhs = self.double(imm) if op == 0x7228 else self.pack(0, imm)
            self.put_double(
                dst,
                ins(
                    "add.f64" if op == 0x7429 else "mul.f64",
                    self.signed_double(src, mod & 256),
                    rhs,
                    kind="fd",
                ),
            )
        elif op == 0x7307 and not src and mod & ~0xC000 == 0x201000:
            mode = ("rni", "rmi", "rpi", "rzi")[mod >> 14 & 3]
            put(dst, self.bits(ins(f"cvt.{mode}.f32.f32", self.f(get(imm)), kind="f")))
        elif op == 0x7305 and not src and mod in (0x207100, 0x203100, 0x20B100):
            x = ins(
                {
                    0x207100: "cvt.rmi.f32.f32",
                    0x203100: "cvt.rni.f32.f32",
                    0x20B100: "cvt.rpi.f32.f32",
                }[mod],
                self.f(get(imm)),
                kind="f",
            )
            put(dst, ins("cvt.rzi.s32.f32", x))
        elif op == 0x7308 and not src and mod == 0x2000:
            put(dst, self.bits(ins("sqrt.approx.ftz.f32", self.f(get(imm)), kind="f")))
        elif op == 0x7308 and not src and mod == 0x800:
            put(dst, self.bits(ins("ex2.approx.ftz.f32", self.f(get(imm)), kind="f")))
        elif (
            op in (0x7208, 0x7A08, 0x7808, 0x7209, 0x7A09, 0x7809, 0x7C08, 0x7C09)
            and mod & ~(0x7820300 if op & 1 else 0x7800300) == 0
        ):
            lhs = get(src)
            if mod & 512:
                lhs = ins("and.b32", lhs, 0x7FFFFFFF)
            if mod & 256:
                lhs = ins("xor.b32", lhs, 0x80000000)
            rhs = self.operand(op, imm & 0x3FFFFFFF if op >> 8 != 0x78 else imm)
            if op >> 8 != 0x78:
                if imm & 0x40000000:
                    rhs = ins("and.b32", rhs, 0x7FFFFFFF)
                if imm >> 31:
                    rhs = ins("xor.b32", rhs, 0x80000000)
            gate = mod >> 23
            if op & 1:
                require(gate in (7, 15))
                fn = "max.f32" if gate == 15 else "min.f32"
                result = self.bits(ins(fn, self.f(lhs), self.f(rhs), kind="f"))
                if mod & 0x20000:
                    nan = ins("setp.nan.f32", self.f(lhs), self.f(rhs), kind="p")
                    result = ins("selp.u32", 0x7FFFFFFF, result, nan)
                put(dst, result)
            else:
                if gate & 8:
                    lhs, rhs = rhs, lhs
                put(dst, ins("selp.u32", lhs, rhs, self.pred(gate & 7)))
        elif op == 0x7C45 and mod in (0x8201400, 0x8201000) and not src:
            cast = "cvt.rn.f32.s32" if mod & 1024 else "cvt.rn.f32.u32"
            put(dst, self.bits(ins(cast, self.uniform(imm), kind="f")))
        elif op in (0x7245, 0x7A45) and mod in (0x201400, 0x201000) and not src:
            cast = "cvt.rn.f32.s32" if mod & 1024 else "cvt.rn.f32.u32"
            put(dst, self.bits(ins(cast, self.operand(op, imm), kind="f")))
        elif op in (0x7220, 0x7820, 0x7A20, 0x7C20) and mod & ~0x10300 in (
            0x200000,
            0x300000,
            0x400000,
            0x600000,
        ):
            lhs = get(src)
            if mod & 512:
                lhs = ins("and.b32", lhs, 0x7FFFFFFF)
            if mod & 256:
                lhs = ins("xor.b32", lhs, 0x80000000)
            register = op in (0x7C20, 0x7220)
            neg = register and imm >> 31
            rhs = self.operand(op, imm & 0x3FFFFFFF if register else imm)
            if register and imm & 0x40000000:
                rhs = ins("and.b32", rhs, 0x7FFFFFFF)
            if neg:
                rhs = ins("xor.b32", rhs, 0x80000000)
            if mod & 0x10000:
                lhs, rhs = self.flush(lhs), self.flush(rhs)
            product = "mul.f32" if mod & 0x10000 else "mul.rn.f32"
            value = ins(product, self.f(lhs), self.f(rhs), kind="f")
            if mod >> 20 in (2, 3, 6):
                scale = {2: "0f3E800000", 3: "0f3F000000", 6: "0f40800000"}[mod >> 20]
                value = ins(product, value, scale, kind="f")
            bits = self.bits(value)
            put(dst, self.flush(bits) if mod & 0x10000 else bits)
        elif op in (0x7B08, 0x7308, 0x7908) and not src and mod in (0x1000, 0x1400):
            x = self.f(self.operand(op - 0x100, imm))
            f = "rcp.approx.ftz.f32" if mod == 0x1000 else "rsqrt.approx.f32"
            put(dst, self.bits(ins(f, x, kind="f")))
        elif op in (0x7302, 0x7B02, 0x7902) and not dst and mod & ~0xE0100 == 0:
            # Division check: choose the exponent-normalizing path if
            # the reciprocal, quotient or residual could lose range.
            def extreme(value):
                exp = ins("shr.u32", value, 23)
                exp = ins("and.b32", exp, 255)
                return ins("setp.gt.u32", ins("sub.u32", exp, 95), 64, kind="p")

            lhs = extreme(get(src))
            rhs = extreme(self.operand(op - 0x100, imm))
            self.set_pred(flag, ins("or.pred", lhs, rhs, kind="p"))
        elif op in (0x7C23, 0x7E23) and mod & ~0x9FF == 0x8000000:
            x, y, z = get(src), self.uniform(imm), get(extra)
            if mod & 256:
                x = ins("xor.b32", x, 0x80000000)
            if mod & 0x800:
                z = ins("xor.b32", z, 0x80000000)
            if op == 0x7E23:
                y, z = z, y
            put(
                dst,
                self.bits(ins("fma.rn.f32", self.f(x), self.f(y), self.f(z), kind="f")),
            )
        elif op in (0x7223, 0x7423, 0x7623, 0x7823, 0x7A23) and mod & ~0xEBFF == 0:
            x = get(src)
            if mod & 512:
                x = ins("and.b32", x, 0x7FFFFFFF)
            if mod & 256:
                x = ins("xor.b32", x, 0x80000000)
            y = get(extra)
            if mod & 0x800:
                y = ins("xor.b32", y, 0x80000000)
            if op in (0x7423, 0x7823):
                z = str(imm)
            else:
                z = (
                    get(imm & 0x7FFFFFFF)
                    if op == 0x7223
                    else self.constant(imm & 0x7FFFFFFF)
                )
                if imm >> 31:
                    z = ins("xor.b32", z, 0x80000000)
            if op not in (0x7423, 0x7623):
                y, z = z, y
            require(
                not (mod & 0x2000 and mod & 0xC000),
                "Unsupported saturated directed FMA",
            )
            mode = ("rn", "rm", "rp", "rz")[mod >> 14 & 3]
            result = ins(f"fma.{mode}.f32", self.f(x), self.f(y), self.f(z), kind="f")
            if mod & 0x2000:
                result = ins("cvt.sat.f32.f32", result, kind="f")
            bits = self.bits(result)
            if op == 0x7823 and extra == 255 and not mod & ~0xFF:
                bits = self.scaled(x, imm, bits)
            put(dst, bits)
        elif op in (0x7221, 0x7621, 0x7421, 0x7E21) and (
            mod & ~0x12300 == 0 or mod == 0xC000
        ):
            x = get(src)
            if mod & 512:
                x = ins("and.b32", x, 0x7FFFFFFF)
            if mod & 256:
                x = ins("xor.b32", x, 0x80000000)
            if op == 0x7421:
                y = str(imm)
            else:
                y = (
                    get(imm & 0x3FFFFFFF)
                    if op == 0x7221
                    else self.uniform(imm & 0x3FFFFFFF)
                    if op == 0x7E21
                    else self.constant(imm & 0x3FFFFFFF)
                )
                if imm & 0x40000000:
                    y = ins("and.b32", y, 0x7FFFFFFF)
                if imm >> 31:
                    y = ins("xor.b32", y, 0x80000000)
            if mod & 0x10000:
                x, y = self.flush(x), self.flush(y)
            result = ins(
                "add.rz.f32" if mod == 0xC000 else "add.f32",
                self.f(x),
                self.f(y),
                kind="f",
            )
            if mod & 0x2000:
                result = ins("cvt.sat.f32.f32", result, kind="f")
            bits = self.bits(result)
            put(dst, self.flush(bits) if mod & 0x10000 else bits)
        elif (
            op in (0x720B, 0x780B, 0x7A0B, 0x7C0B)
            and not dst
            and mod & ~0x78FFF00 == 0x700000
        ):
            lhs = get(src)
            if mod & 512:
                lhs = ins("and.b32", lhs, 0x7FFFFFFF)
            if mod & 256:
                lhs = ins("xor.b32", lhs, 0x80000000)
            flipped = op != 0x780B and imm >> 31
            absolute = op == 0x720B and imm & 0x40000000
            rhs = self.operand(
                op,
                imm & 0x3FFFFFFF if absolute else imm & 0x7FFFFFFF if flipped else imm,
            )
            if absolute:
                rhs = ins("and.b32", rhs, 0x7FFFFFFF)
            if flipped:
                rhs = ins("xor.b32", rhs, 0x80000000)
            if mod & 0x10000:
                lhs, rhs = self.flush(lhs), self.flush(rhs)
            rel = mod >> 12 & 15
            require(1 <= rel <= 14)
            cmp = (
                "",
                "lt",
                "eq",
                "le",
                "gt",
                "ne",
                "ge",
                "num",
                "nan",
                "ltu",
                "equ",
                "leu",
                "gtu",
                "neu",
                "geu",
            )[rel]
            if op == 0x720B and imm == 255 and cmp in ("neu", "eq"):
                # Compare to RZ without flushing subnormals. Both signed
                # zeros compare equal and every NaN is unordered.
                magnitude = ins("and.b32", lhs, 0x7FFFFFFF)
                value = ins(f"setp.{cmp[:2]}.u32", magnitude, 0, kind="p")
            else:
                value = ins(f"setp.{cmp}.f32", self.f(lhs), self.f(rhs), kind="p")
            gate = mod >> 23 & 15
            if gate != 7:
                p = self.pred(gate & 7)
                if gate & 8:
                    p = ins("not.pred", p, kind="p")
                require(mod & 0xC00 != 0xC00)
                value = ins(
                    ("and.pred", "or.pred", "xor.pred")[mod >> 10 & 3],
                    value,
                    p,
                    kind="p",
                )
            else:
                require(not mod & 0xC00)
            self.set_pred(flag, value)
        else:
            return False
        return True
