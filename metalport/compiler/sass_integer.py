"""Integer word pairs and carry predicates for SM89 device code."""

from .ir import require


class Integer:
    def __init__(
        self, emit, get, put, pred, set_pred, uniform, set_uniform, constant, wide_arg
    ):
        self.emit = emit
        self.get = get
        self.put = put
        self.pred = pred
        self.set_pred = set_pred
        self.uniform = uniform
        self.set_uniform = set_uniform
        self.constant = constant
        self.wide_arg = wide_arg

    def ins(self, op, *args, kind="r"):
        return self.emit(kind, (op, ", ".join(map(str, args))))

    def pair(self, base):
        if base == 255:
            return "0"
        require(base % 2 == 0, "Odd SASS integer pair")
        return self.join(self.get(base), self.get(base + 1))

    def join(self, lo, hi):
        ins = self.ins
        low = ins("cvt.u64.u32", lo, kind="d")
        high = ins("cvt.u64.u32", hi, kind="d")
        upper = ins("shl.b64", high, 32, kind="d")
        return ins("or.b64", low, upper, kind="d")

    def split(self, value):
        hi = self.ins("shr.u64", value, 32, kind="d")
        return self.ins("cvt.u32.u64", value), self.ins("cvt.u32.u64", hi)

    def operand(self, op, imm):
        mode = op >> 8 & 15
        if mode == 2:
            return self.get(imm)
        if mode == 8:
            return str(imm)
        if mode == 10:
            return self.constant(imm)
        if mode == 12:
            return self.uniform(imm)
        require(False, "Unknown SASS operand bank")

    def bit(self, index):
        return self.ins("selp.u32", 1, 0, self.pred(index))

    def upper(self, src, extra, shift):
        ins = self.ins
        if not shift:
            return self.get(extra)
        hi = ins("shl.b32", self.get(extra), shift)
        low = ins("shr.u32", self.get(src), 32 - shift)
        return ins("or.b32", hi, low)

    def truth(self, table, inputs, predicate):
        """Compile a three-input truth table by Shannon expansion."""
        suffix, kind = ("pred", "p") if predicate else ("b32", "r")

        def logic(op, *xs):
            return self.ins(f"{op}.{suffix}", *xs, kind=kind)

        def visit(code, level):
            if not level:
                return bool(code)
            n = 1 << (level - 1)
            low, high = code & ((1 << n) - 1), code >> n
            x = inputs[3 - level]
            if low == high or x is False:
                return visit(low, level - 1)
            if x is True:
                return visit(high, level - 1)
            left, right = visit(low, level - 1), visit(high, level - 1)
            if left == right:
                return left
            if left is False:
                return x if right is True else logic("and", x, right)
            if right is True:
                return logic("or", x, left)
            inverse = logic("not", x)
            if right is False:
                return inverse if left is True else logic("and", inverse, left)
            if left is True:
                return logic("or", inverse, right)
            return logic("or", logic("and", inverse, left), logic("and", x, right))

        result = visit(table, 3)
        if isinstance(result, bool):
            if predicate:
                return self.ins("mov.pred", int(result), kind="p")
            return str(0xFFFFFFFF if result else 0)
        return result

    def decode(self, op, dst, src, imm, mod, condition):
        ins, get, put = self.ins, self.get, self.put
        extra = mod & 255
        flag = mod >> 17 & 7
        if (op, mod) in ((0x7836, 0), (0x7C36, 0x8000000)):
            neg = op == 0x7C36 and imm >> 31
            put(
                dst,
                ins(
                    "sub.u32" if neg else "add.u32",
                    get(src),
                    self.operand(op, imm & 0x7FFFFFFF if neg else imm),
                ),
            )
            return True
        if op in (0x7C10, 0x7C0C, 0x7C24, 0x7C25, 0x7C27, 0x7D12, 0x7C12, 0x7D06):
            require(mod & 0x8000000, "Missing uniform SASS flag")
            mod ^= 0x8000000
        if op in (0x7290, 0x7890) and mod & ~63 == 0xFFFE800:
            val = ins(
                "add.u32", self.uniform(src), imm if op == 0x7890 else self.uniform(imm)
            )
            self.set_uniform(dst, ins("sub.u32", val, self.uniform(extra)))
        elif op == 0x7C0F and mod & ~0x40000FF == 0xB800100:
            fn = "max.s32" if mod & 0x4000000 else "min.s32"
            put(dst, ins(fn, ins(fn, get(src), self.uniform(imm)), get(extra)))
        elif op == 0x7446 and mod & ~255 == 0x7800900:
            put(dst, ins("max.s32", ins("sub.u32", get(src), get(extra)), imm))
        elif op == 0x7896 and imm < 65536 and mod & ~63 == 0x8000000:
            self.set_uniform(
                dst, ins("prmt.b32", self.uniform(src), self.uniform(extra), imm)
            )
        elif op == 0x7C11 and mod & ~0xF800 == 0xF8E00FF:
            put(
                dst,
                ins(
                    "add.u32",
                    ins("shl.b32", get(src), mod >> 11 & 31),
                    self.uniform(imm),
                ),
            )
        elif op == 0x7291 and mod & ~0xF800 == 0xF8E003F:
            shifted = ins("shl.b32", self.uniform(src), mod >> 11 & 31)
            self.set_uniform(
                dst,
                ins(
                    "sub.u32" if imm >> 31 else "add.u32",
                    shifted,
                    self.uniform(imm & 0x7FFFFFFF),
                ),
            )
        elif op == 0x7211 and mod & ~0xF800 == 0x78F02FF:
            high = ins("shr.s32", get(src), 32 - (mod >> 11 & 31))
            put(dst, ins("add.u32", high, get(imm)))
        elif op in (0x7246, 0x7846, 0x7C46, 0x7E46, 0x7248, 0x7848, 0x7C48):
            fused = op & 255 == 0x46
            mode = mod & ~(0x4000100 | (0xFF if fused else 0) | 0x1000)
            require(
                mode
                == (
                    (0x3800000 if fused else 0x3FE0000)
                    | (0x8000000 if op >= 0x7C00 else 0)
                ),
                "Invalid VI min/max",
            )
            x = get(src)
            y = self.operand(0x7C46 if op == 0x7E46 else op, imm)
            if fused:
                z = get(extra)
                if op == 0x7E46:
                    y, z = z, y
                x, y = ins("add.u32", x, y), z
            fn = ("max" if mod & 0x4000000 else "min") + (
                ".s32" if mod & 256 else ".u32"
            )
            result = ins(fn, x, y)
            put(dst, ins("max.s32", result, 0) if mod & 0x1000 else result)
        elif op == 0x7816 and imm < 65536 and mod < 256:
            put(dst, ins("prmt.b32", get(src), get(extra), imm))
        elif (
            op == 0x7D06 and not src and mod in (0x201000, 0x201400) and condition == 7
        ):
            value = ins(
                "cvt.rn.f32.s32" if mod & 1024 else "cvt.rn.f32.u32",
                self.uniform(imm),
                kind="f",
            )
            put(dst, ins("mov.b32", value))
        elif op == 0x7C13 and not src and mod == 0x8000000:
            put(dst, ins("abs.s32", self.uniform(imm)))
        elif (
            op in (0x728C, 0x788C)
            and not dst
            and condition == 7
            and flag < 7
            and (
                mod & ~0x38E7270 == 0x8700000
                or mod & ~0xE7370 == 0xBF00000
                or mod & ~0x78E7270 == 0x8700500
            )
            and (mod >> 12 & 7) in range(1, 7)
        ):
            relation = ("", "lt", "eq", "le", "gt", "ne", "ge")[mod >> 12 & 7]
            kind = "s32" if mod & 512 else "u32"
            left, right = self.uniform(src), self.uniform(imm) if op == 0x728C else imm
            if mod & 256:
                # EX compares the high words and takes the saved low-word
                # comparison on equality, including a low-word borrow.
                require(
                    relation in ("ge", "le", "gt", "lt", "ne", "eq") and not mod & 128
                )
                prior = self.pred(8 + (mod >> 4 & 7))
                strict = {"ge": "gt", "le": "lt", "eq": "ne"}.get(relation, relation)
                cmp = ins(f"setp.{strict}.{kind}", left, right, kind="p")
                eq = ins("setp.eq.u32", left, right, kind="p")
                tie = ins("and.pred", eq, prior, kind="p")
                result = tie if relation == "eq" else ins("or.pred", cmp, tie, kind="p")
            else:
                require(mod & 240 == 112)
                result = ins(f"setp.{relation}.{kind}", left, right, kind="p")
            if not mod & 0x400 and mod >> 23 & 7 != 7:
                result = ins(
                    "and.pred", result, self.pred(8 + (mod >> 23 & 7)), kind="p"
                )
            if mod & 1024:
                gate = self.pred(8 + (mod >> 23 & 7))
                if mod & 0x4000000:
                    gate = ins("not.pred", gate, kind="p")
                result = ins("or.pred", result, gate, kind="p")
            self.set_pred(8 + flag, result)
        elif op == 0x789C and not (src or dst or imm) and mod & ~0xE0000 == 0x3F0E870:
            self.set_pred(8 + flag, ins("setp.ne.u32", 0, 0, kind="p"))
        elif op == 0x7290 and mod & ~0x3800000 == 0x87FE53F:
            value = ins("add.u32", ins("not.b32", self.uniform(src)), self.uniform(imm))
            self.set_uniform(dst, ins("add.u32", value, self.bit(8 + (mod >> 23 & 7))))
        elif (
            op in (0x7887, 0x7287) and mod & ~0x7800000 == 0x8000000 and condition == 7
        ):
            a, b = self.uniform(src), imm if op == 0x7887 else self.uniform(imm)
            if mod & 0x4000000:
                a, b = b, a
            self.set_uniform(dst, ins("selp.u32", a, b, self.pred(8 + (mod >> 23 & 7))))
        elif (
            op == 0x7290
            and mod & ~0xE0000 == 0xFF1E13F
            and flag < 7
            and condition == 7
            and imm < 64
        ):
            x, y = self.uniform(src), self.uniform(imm)
            self.set_pred(8 + flag, ins("setp.ge.u32", y, x, kind="p"))
            self.set_uniform(dst, ins("sub.u32", y, x))
        elif op in (0x7890, 0x7290) and mod & ~0x13F == 0xFFFE000:
            x = self.uniform(src)
            y = imm if op == 0x7890 else self.uniform(imm & 0x7FFFFFFF)
            if mod & 256:
                x = ins("neg.s32", x)
            value = ins("sub.u32" if op == 0x7290 and imm >> 31 else "add.u32", x, y)
            if extra != 63:
                value = ins("add.u32", value, self.uniform(extra))
            self.set_uniform(dst, value)
        elif op == 0x7C19 and mod == 0x80006FF:
            put(dst, ins("shl.b32", get(src), self.uniform(imm)))
        elif op == 0x7299 and mod & ~63 == 0x8010200 and condition == 7:
            # SHF.L.U64.HI clamps the shift at 32.
            count = ins("min.u32", self.uniform(imm), 32)
            high = ins("shl.b32", self.uniform(extra), count)
            low = ins("shr.u32", self.uniform(src), ins("sub.u32", 32, count))
            self.set_uniform(dst, ins("or.b32", high, low))
        elif op in (0x7301, 0x7309) and not src and not mod and imm <= 255:
            # BREV and POPC operate on a single register. The assembler
            # emits separate instructions for the halves of a wide input.
            put(dst, ins("brev.b32" if op == 0x7301 else "popc.b32", get(imm)))
        elif op == 0x7300 and not src and mod == 0xE0000:
            put(dst, ins("sub.u32", 31, ins("clz.b32", get(imm))))
        elif op == 0x7890 and mod & ~0x7E003F == 0xF81E100 and condition == 7:
            # UIADD3 with two carries. A negated first operand supplies
            # the implicit one in the subtraction before adding C.
            second = mod >> 20 & 7
            require(flag < 7 and second < 7 and second != flag)
            x, z = self.uniform(src), self.uniform(extra)
            diff = ins("sub.u32", imm, x)
            value = ins("add.u32", diff, z)
            self.set_pred(8 + flag, ins("setp.le.u32", x, imm, kind="p"))
            self.set_pred(8 + second, ins("setp.lt.u32", value, diff, kind="p"))
            self.set_uniform(dst, value)
        elif op == 0x7890 and mod & ~0x380E000 == 0x87E053F and condition == 7:
            value = ins("add.u32", ins("not.b32", self.uniform(src)), imm)
            x = self.bit(8 + (mod >> 23 & 7))
            y = self.bit(8 + (mod >> 13 & 7))
            self.set_uniform(dst, ins("add.u32", ins("add.u32", value, x), y))
        elif op == 0x7890 and mod & ~0x3800000 == 0x87FE43F:
            v = ins("add.u32", self.uniform(src), imm)
            self.set_uniform(dst, ins("add.u32", v, self.bit(8 + (mod >> 23 & 7))))
        elif (
            op == 0x7892 and mod & ~0xE0000 == 0xF80C03F and condition == 7 and flag < 7
        ):
            v = ins("and.b32", self.uniform(src), imm)
            if dst != 255:
                self.set_uniform(dst, v)
            self.set_pred(8 + flag, ins("setp.ne.u32", v, 0, kind="p"))
        elif op == 0x7891 and mod & ~0xF800 == 0xF8F023F and (shift := mod >> 11 & 31):
            v = ins("shr.s32", self.uniform(src), 32 - shift)
            self.set_uniform(dst, ins("add.u32", v, imm))
        elif op == 0x7811 and mod & ~0x380F800 == 0xF06FF and (shift := mod >> 11 & 31):
            v = ins("shr.s32", get(src), 32 - shift)
            put(dst, ins("add.u32", ins("add.u32", v, imm), self.bit(mod >> 23 & 7)))
        elif op == 0x7446 and mod & ~255 == 0x3800000:
            put(dst, ins("min.u32", ins("add.u32", get(src), get(extra)), imm))
        elif op == 0x7892 and mod in (0xF8E3C3F, 0xF8EC03F) and condition == 7:
            logic = "xor.b32" if mod == 0xF8E3C3F else "and.b32"
            self.set_uniform(dst, ins(logic, self.uniform(src), imm))
        elif op == 0x7899 and mod >> 8 == 0x80012 and 0 < imm < 32 and condition == 7:
            hi = ins("shl.b32", self.uniform(extra), 32 - imm)
            lo = ins("shr.u32", self.uniform(src), imm)
            self.set_uniform(dst, ins("or.b32", lo, hi))
        elif (
            op == 0x7899
            and mod >> 8 == 0x80114
            and src == 63
            and imm < 32
            and condition == 7
        ):
            self.set_uniform(dst, ins("shr.s32", self.uniform(extra), imm))
        elif op == 0x7899 and mod >> 8 == 0x80116 and src == 63 and imm < 32:
            self.set_uniform(dst, ins("shr.u32", self.uniform(extra), imm))
        elif op == 0x7291 and mod & ~0x3800000 == 0x80F0E3F:
            sign = ins("shr.s32", self.uniform(src), 31)
            v = ins("add.u32", sign, self.uniform(imm))
            self.set_uniform(dst, ins("add.u32", v, self.bit(8 + (mod >> 23 & 7))))
        elif op == 0x7424 and src == 255 and mod & ~0x3800000 == 0xE06FF:
            put(dst, ins("add.u32", imm, self.bit(mod >> 23 & 7)))
        elif op == 0x7D12 and not src and mod in (0x301400, 0x301000):
            require(not imm % 2)
            value = self.join(self.uniform(imm), self.uniform(imm + 1))
            f = ins(
                "cvt.rn.f32.s64" if mod == 0x301400 else "cvt.rn.f32.u64",
                value,
                kind="f",
            )
            put(dst, ins("mov.b32", f))
        elif op == 0x74A4 and mod >> 8 in (0xF8E02, 0xF8E00) and extra < 63:
            self.set_uniform(
                dst, ins("mad.lo.u32", self.uniform(src), self.uniform(extra), imm)
            )
        elif op == 0x7290 and imm >> 31 and src != 63 and mod & ~0x3800000 == 0x87FE43F:
            value = ins(
                "add.u32",
                self.uniform(src),
                ins("not.b32", self.uniform(imm & 0x7FFFFFFF)),
            )
            self.set_uniform(dst, ins("add.u32", value, self.bit(8 + (mod >> 23 & 7))))
        elif op == 0x7824 and mod >> 8 == 0x78E0A:
            value = ins("mul.lo.u32", get(src), imm)
            put(dst, ins("sub.u32", value, get(extra)))
        elif (
            op == 0x7290
            and imm >> 31
            and src != 63
            and mod & ~0xE0000 == 0xFF1E03F
            and flag < 7
        ):
            left = self.uniform(src)
            right = self.uniform(imm & 0x7FFFFFFF)
            self.set_pred(flag + 8, ins("setp.ge.u32", left, right, kind="p"))
            self.set_uniform(dst, ins("sub.u32", left, right))
        elif op == 0x7890 and mod & ~0xE0000 == 0xFF1E03F and flag < 7:
            value = ins("add.u32", self.uniform(src), imm)
            self.set_pred(
                flag + 8, ins("setp.lt.u32", value, self.uniform(src), kind="p")
            )
            self.set_uniform(dst, value)
        elif (
            op == 0x7211
            and mod & ~0x380F800 == 0xF06FF
            or op == 0x7C11
            and mod & ~0x380F800 == 0x80F06FF
        ):
            shift = mod >> 11 & 31
            partial = ins("shr.s32", get(src), 32 - shift if shift else 31)
            value = ins(
                "add.u32", partial, self.uniform(imm) if op == 0x7C11 else get(imm)
            )
            put(dst, ins("add.u32", value, self.bit(mod >> 23 & 7)))
        elif op == 0x7E25 and mod >> 8 == 0xF8E00:
            require(not dst % 2 and not imm % 2)
            mul = ins("mul.wide.u32", get(src), get(extra), kind="d")
            add = self.join(self.uniform(imm), self.uniform(imm + 1))
            lo, hi = self.split(ins("add.u64", mul, add, kind="d"))
            put(dst, lo)
            put(dst + 1, hi)
        elif op == 0x7290 and mod & ~0x3800000 == 0x87FE43F and not imm >> 31:
            a = ins("add.u32", self.uniform(src), self.uniform(imm))
            self.set_uniform(dst, ins("add.u32", a, self.bit(8 + (mod >> 23 & 7))))
        elif op == 0x7292 and mod == 0xF8E3C3F:
            self.set_uniform(dst, ins("xor.b32", self.uniform(src), self.uniform(imm)))
        elif op == 0x7624 and mod >> 8 == 0x78E02 and imm >> 31:
            value = ins("mul.lo.u32", get(src), get(extra))
            put(dst, ins("sub.u32", value, self.constant(imm & 0x7FFFFFFF)))
        elif op == 0x7424 and mod >> 8 == 0x78E02:
            put(dst, ins("mad.lo.u32", get(src), get(extra), imm))
        elif op == 0x7C02 and mod == 0x8000F00 and not src:
            put(dst, "0" if imm == 63 else self.uniform(imm))
        elif op == 0x7C07 and mod & ~0x7800000 == 0x8000000:
            left, right = get(src), self.uniform(imm)
            if mod & 0x4000000:
                left, right = right, left
            put(dst, ins("selp.u32", left, right, self.pred(mod >> 23 & 7)))
        elif op == 0x7A24 and mod >> 8 == 0x78E0A:
            put(
                dst,
                ins(
                    "sub.u32",
                    ins("mul.lo.u32", get(src), self.constant(imm)),
                    get(extra),
                ),
            )
        elif op == 0x7811 and mod & ~0xF800 == 0x78F02FF:
            shift = mod >> 11 & 31
            value = ins("shr.s32", get(src), 32 - shift if shift else 31)
            put(dst, ins("add.u32", value, imm))
        elif op in (0x7290, 0x7890) and mod == 0xFFFE13F:
            left = imm if op == 0x7890 else "0" if imm == 63 else self.uniform(imm)
            self.set_uniform(dst, ins("sub.u32", left, self.uniform(src)))
        elif op == 0x7C17 and mod in (0xF800000, 0xB800000):
            put(
                dst,
                ins(
                    "max.u32" if mod == 0xF800000 else "min.u32",
                    get(src),
                    self.uniform(imm),
                ),
            )
        elif (
            op == 0x7290 and mod & ~0xE0000 == 0xFF1E03F and not imm >> 31 and flag < 7
        ):
            result = ins("add.u32", self.uniform(src), self.uniform(imm))
            self.set_pred(
                8 + flag, ins("setp.lt.u32", result, self.uniform(src), kind="p")
            )
            self.set_uniform(dst, result)
        elif op == 0x7882 and not src and not mod:
            self.set_uniform(dst, imm)
        elif op == 0x7292 and src == 63 and mod == 0xF8E333F:
            self.set_uniform(dst, ins("not.b32", self.uniform(imm)))
        elif op == 0x7291 and mod & ~0xF800 == 0xF8F003F:
            shift = mod >> 11 & 31
            require(shift > 0)
            value = ins("shr.u32", self.uniform(src), 32 - shift)
            self.set_uniform(dst, ins("add.u32", self.uniform(imm), value))
        elif op == 0x7E24 and mod & ~0x3800000 == 0x80E06FF and src == 255:
            value = self.uniform(imm & 0x7FFFFFFF)
            if imm >> 31:
                value = ins("not.b32", value)
            put(dst, ins("add.u32", value, self.bit(mod >> 23 & 7)))
        elif op == 0x7E24 and mod >> 8 in (0xF8E02, 0xF8E00) and extra != 255:
            addend = self.uniform(imm & 0x7FFFFFFF)
            if imm >> 31:
                addend = ins("sub.u32", 0, addend)
            put(dst, ins("mad.lo.u32", get(src), get(extra), addend))
        elif op == 0x7A11 and mod & ~0xF800 == 0x78E00FF:
            shifted = ins("shl.b32", get(src), mod >> 11 & 31)
            put(
                dst,
                ins(
                    "sub.u32" if imm >> 31 else "add.u32",
                    shifted,
                    self.constant(imm & 0x7FFFFFFF),
                ),
            )
        elif op in (0x7211, 0x7A11) and mod & ~0xF800 == 0x78F00FF:
            shift = mod >> 11 & 31
            require(shift > 0)
            value = ins("shr.u32", get(src), 32 - shift)
            put(dst, ins("add.u32", self.operand(op, imm), value))
        elif (
            op == 0x781C
            and not dst
            and not src
            and not imm
            and mod & ~0x38EFF7F == 0x700000
            and condition == 7
        ):
            ids = (mod >> 23 & 7, mod >> 13 & 7, mod >> 4 & 7)
            lut = (mod >> 8 & 31) * 8 + (mod & 7)
            self.set_pred(
                flag,
                self.truth(
                    lut,
                    [
                        True
                        if t == 7
                        else self.pred(t + (8 if j == 2 and mod & 8 else 0))
                        for j, t in enumerate(ids)
                    ],
                    True,
                ),
            )
        elif op == 0x7619 and mod >> 8 == 0x102:
            # PTX variable 32-bit shifts return zero for counts >=32.
            # Both low-word terms agree at 32, and both vanish past 63.
            shift = get(extra)
            left = ins("shl.b32", self.constant(imm), shift)
            carry = ins("shr.u32", get(src), ins("sub.u32", 32, shift))
            upper = ins("shl.b32", get(src), ins("sub.u32", shift, 32))
            put(dst, ins("or.b32", left, ins("or.b32", carry, upper)))
        elif op == 0x7219 and (mod == 0x6FF or (src == 255 and mod >> 8 == 0x116)):
            lhs = get(src if mod == 0x6FF else extra)
            put(dst, ins("shl.b32" if mod == 0x6FF else "shr.u32", lhs, get(imm)))
        elif op == 0x7811 and mod & ~0xF800 == 0x78E00FF:
            put(dst, ins("add.u32", ins("shl.b32", get(src), mod >> 11 & 31), imm))
        elif op in (0x7210, 0x7A10, 0x7810, 0x7C10) and mod & ~0x9FF == 0x7FFE000:
            lhs = get(src)
            if mod & 256:
                lhs = ins("neg.s32", lhs)
            sub = op != 0x7810 and imm >> 31
            rhs = self.operand(op, imm & 0x7FFFFFFF if sub else imm)
            value = ins("sub.u32" if sub else "add.u32", lhs, rhs)
            if extra != 255:
                value = ins("sub.u32" if mod & 2048 else "add.u32", value, get(extra))
            put(dst, value)
        elif (
            op in (0x720C, 0x780C, 0x7A0C, 0x7C0C)
            and mod & ~0x78E7600 == 0x700070
            and not dst
        ):
            rel = mod >> 12 & 7
            require(1 <= rel <= 6)
            cmp = ("", "lt", "eq", "le", "gt", "ne", "ge")[rel]
            ty = "s32" if mod & 512 else "u32"
            result = ins(f"setp.{cmp}.{ty}", get(src), self.operand(op, imm), kind="p")
            gate = mod >> 23 & 15
            if gate != 7:
                cond = self.pred(gate & 7)
                if gate & 8:
                    cond = ins("not.pred", cond, kind="p")
                result = ins(
                    "or.pred" if mod & 1024 else "and.pred", result, cond, kind="p"
                )
            else:
                require(not mod & 1024)
            self.set_pred(flag, result)
        elif op == 0x7899 and mod >> 8 == 0x80102 and 0 < imm < 32 and condition == 7:
            high = ins("shl.b32", self.uniform(extra), imm)
            low = ins("shr.u32", self.uniform(src), 32 - imm)
            self.set_uniform(dst, ins("or.b32", high, low))
        elif op == 0x7899 and mod == 0x800063F and imm < 32 and condition == 7:
            self.set_uniform(dst, ins("shl.b32", self.uniform(src), imm))
        elif op == 0x7211 and mod & ~0xEF800 == 0x78000FF and condition == 7:
            val = ins("shl.b32", get(src), mod >> 11 & 31)
            require(not imm >> 31 or flag == 7)
            result = ins(
                "sub.u32" if imm >> 31 else "add.u32", val, get(imm & 0x7FFFFFFF)
            )
            if flag != 7:
                self.set_pred(flag, ins("setp.lt.u32", result, val, kind="p"))
            put(dst, result)
        elif op == 0x7211 and mod & ~0x380F8FF == 0xF0400:
            val = self.upper(src, extra, mod >> 11 & 31)
            result = ins("add.u32", val, get(imm))
            put(dst, ins("add.u32", result, self.bit(mod >> 23 & 7)))
        elif op == 0x7805 and not src and not imm and mod == 0x1FF00 and condition == 7:
            require(dst % 2 == 0)
            put(dst, "0")
            put(dst + 1, "0")
        elif op == 0x7C10 and mod >> 8 == 0x7FFE0:
            rhs = self.uniform(imm & 0x7FFFFFFF)
            val = ins("sub.u32" if imm >> 31 else "add.u32", get(src), rhs)
            put(dst, ins("add.u32", val, get(extra)))
        elif op == 0x7819 and 0 < imm < 32 and mod >> 8 in (0x10, 0x12):
            lo = ins("shr.u32", get(src), imm)
            hi = ins("shl.b32", get(extra), 32 - imm)
            put(dst, ins("or.b32", lo, hi))
        elif op == 0x7819 and imm < 32 and src == 255 and mod >> 8 in (0x114, 0x116):
            put(
                dst, ins("shr.s32" if mod >> 8 == 0x114 else "shr.u32", get(extra), imm)
            )
        elif op == 0x7819 and mod == 0x6FF and imm < 32:
            put(dst, ins("shl.b32", get(src), imm))
        elif op == 0x7625 and mod >> 8 == 0x78E00 and condition == 7:
            require(dst % 2 == 0)
            product = ins("mul.wide.u32", get(src), get(extra), kind="d")
            lo, hi = self.split(ins("add.u64", product, self.wide_arg(imm), kind="d"))
            put(dst, lo)
            put(dst + 1, hi)
        elif op == 0x7C82 and not src and mod == 0x8000000 and condition == 7:
            self.set_uniform(dst, 0 if imm == 63 else self.uniform(imm))
        elif (
            op == 0x7899
            and src == 63
            and imm < 32
            and mod >> 8 == 0x80114
            and condition == 7
        ):
            self.set_uniform(dst, ins("shr.s32", self.uniform(extra), imm))
        elif op == 0x7811 and mod & ~0xF800 == 0x78F00FF:
            put(dst, ins("add.u32", imm, self.upper(src, 255, mod >> 11 & 31)))
        elif op == 0x78A4 and mod >> 8 in (0xF8E02, 0xF8E00):
            self.set_uniform(
                dst, ins("mad.lo.u32", self.uniform(src), imm, self.uniform(extra))
            )
        elif (
            op in (0x72A5, 0x78A5) and mod >> 8 in (0xF8E02, 0xF8E00) and condition == 7
        ):
            require(dst % 2 == 0)
            fn = "mul.wide.s32" if mod & 512 else "mul.wide.u32"
            prod = ins(
                fn,
                self.uniform(src),
                self.uniform(imm) if op == 0x72A5 else imm,
                kind="d",
            )
            if extra != 63:
                require(extra % 2 == 0 and extra < 62)
                prod = ins(
                    "add.u64",
                    prod,
                    self.join(self.uniform(extra), self.uniform(extra + 1)),
                    kind="d",
                )
            lo, hi = self.split(prod)
            self.set_uniform(dst, lo)
            self.set_uniform(dst + 1, hi)
        elif op == 0x72A4 and mod >> 8 in (0xF8E02, 0xF8E00) and condition == 7:
            self.set_uniform(
                dst,
                ins(
                    "mad.lo.u32",
                    self.uniform(src),
                    self.uniform(imm),
                    0 if extra == 63 else self.uniform(extra),
                ),
            )
        elif (
            op == 0x7290
            and src == 63
            and imm >> 31
            and condition == 7
            and mod & ~0xE0000 == 0xFF1E03F
        ):
            rhs = self.uniform(imm & 0x7FFFFFFF)
            require(flag != 7)
            self.set_pred(8 + flag, ins("setp.eq.u32", rhs, 0, kind="p"))
            self.set_uniform(dst, ins("neg.s32", rhs))
        elif (
            op == 0x7290
            and src == 63
            and imm >> 31
            and condition == 7
            and mod & ~0x3800000 == 0x87FE43F
        ):
            rhs = ins("not.b32", self.uniform(imm & 0x7FFFFFFF))
            self.set_uniform(dst, ins("add.u32", rhs, self.bit(8 + (mod >> 23 & 7))))
        elif op == 0x7287 and mod == 0xC000000 and condition == 7:
            self.set_uniform(
                dst, ins("selp.u32", self.uniform(imm), self.uniform(src), self.pred(8))
            )
        elif op == 0x7A07 and mod & ~0x7800000 == 0:
            yes, no = get(src), self.constant(imm)
            if mod & 0x4000000:
                yes, no = no, yes
            put(dst, ins("selp.u32", yes, no, self.pred(mod >> 23 & 7)))
        elif op in (0x7C24, 0x7224) and mod >> 8 == 0x78E0A:
            product = ins("mul.lo.u32", get(src), self.operand(op, imm))
            put(dst, ins("sub.u32", product, get(extra)))
        elif op == 0x7C24 and mod >> 8 == 0x78E02:
            put(dst, ins("mad.lo.u32", get(src), self.uniform(imm), get(extra)))
        elif op in (0x7212, 0x7A12, 0x7812, 0x7C12) and mod in (0x78E3CFF, 0x78E33FF):
            rhs = self.operand(op, imm)
            put(
                dst,
                ins("not.b32", rhs)
                if mod == 0x78E33FF
                else ins("xor.b32", get(src), rhs),
            )
        elif op in (0x7212, 0x7A12, 0x7812, 0x7C12) and mod & ~0xE0000 in (
            0x780FCFF,
            0x780C0FF,
        ):
            value = ins(
                "or.b32" if mod >> 8 & 255 == 0xFC else "and.b32",
                get(src),
                self.operand(op, imm),
            )
            if flag != 7:
                require(condition == 7)
                self.set_pred(flag, ins("setp.ne.u32", value, 0, kind="p"))
            if dst != 255:
                put(dst, value)
        elif op in (0x7212, 0x7A12, 0x7812, 0x7C12) and mod & ~0xEFFFF == 0x7800000:
            values = (get(src), self.operand(op, imm), get(extra))
            value = self.truth(
                mod >> 8 & 255, [False if x == "0" else x for x in values], False
            )
            if flag != 7:
                self.set_pred(flag, ins("setp.ne.u32", value, 0, kind="p"))
            if dst != 255:
                put(dst, value)
        elif op in (0x7225, 0x7C25) and mod == 0x78E02FF:
            require(not dst % 2)
            product = ins("mul.wide.s32", get(src), self.operand(op, imm), kind="d")
            lo, hi = self.split(product)
            put(dst, lo)
            put(dst + 1, hi)
        elif op == 0x781A and not mod and 1 <= imm <= 32:
            put(dst, ins("and.b32", get(src), (1 << imm) - 1))
        elif op == 0x781A and mod == 0x200 and 1 <= imm <= 32:
            shift = 32 - imm
            put(dst, ins("shr.s32", ins("shl.b32", get(src), shift), shift))
        elif op == 0x7827 and mod >> 8 == 0x78E02:
            product = ins("mul.wide.s32", get(src), imm, kind="d")
            if extra != 255:
                product = ins("add.u64", product, self.pair(extra), kind="d")
            put(dst, self.split(product)[1])
        elif (
            op in (0x7225, 0x7A25, 0x7C25, 0x7825, 0x7227, 0x7A27, 0x7C27)
            and mod & ~0xE00FF == 0x7800000
        ):
            # IMAD.WIDE.U32 and IMAD.HI.U32 include the low addend
            # carry, and optionally write the carry out of bit 63.
            require(condition == 7 or flag == 7, "Predicated SASS carry")
            product = ins("mul.wide.u32", get(src), self.operand(op, imm), kind="d")
            value = (
                product
                if extra == 255
                else ins("add.u64", product, self.pair(extra), kind="d")
            )
            if flag != 7:
                self.set_pred(flag, ins("setp.lt.u64", value, product, kind="p"))
            lo, hi = self.split(value)
            if op & 255 == 0x25:
                require(dst % 2 == 0, "Odd SASS product pair")
                put(dst, lo)
                put(dst + 1, hi)
            else:
                put(dst, hi)
        elif op == 0x7210 and mod & ~0x7E00FF == 0x781E800 and imm >> 31:
            # A - B - C. Each outgoing carry is the complement of
            # its borrow. The high word consumes both predicates.
            other = mod >> 20 & 7
            require(condition == 7 and flag < 7 and other < 7 and other != flag)
            left, right, last = get(src), get(imm & 0x7FFFFFFF), get(extra)
            first = ins("sub.u32", left, right)
            self.set_pred(flag, ins("setp.ge.u32", left, right, kind="p"))
            self.set_pred(other, ins("setp.ge.u32", first, last, kind="p"))
            put(dst, ins("sub.u32", first, last))
        elif (
            op in (0x7210, 0x7A10, 0x7810, 0x7C10)
            and mod & ~0x7E01FF == 0x781E000
            and flag < 7
            and extra < 255
        ):
            require(condition == 7)
            other = mod >> 20 & 7
            require(other < 7 and other != flag)
            operand = self.operand(op, imm)
            if mod & 256:
                first = ins("sub.u32", operand, get(src))
                carry = ins("setp.ge.u32", operand, get(src), kind="p")
            else:
                first = ins("add.u32", get(src), operand)
                carry = ins("setp.lt.u32", first, get(src), kind="p")
            second = ins("add.u32", first, get(extra))
            self.set_pred(flag, carry)
            self.set_pred(other, ins("setp.lt.u32", second, first, kind="p"))
            put(dst, second)
        elif (
            op in (0x7210, 0x7810, 0x7A10, 0x7C10)
            and mod & ~0xE0100 == 0x7F1E0FF
            and flag != 7
        ):
            require(condition == 7)
            flipped = op != 0x7810 and imm >> 31
            lhs = get(src)
            rhs = self.operand(op, imm & 0x7FFFFFFF if flipped else imm)
            if mod & 256:
                require(not flipped)
                lhs, rhs = rhs, lhs
                flipped = True
            result = ins("sub.u32" if flipped else "add.u32", lhs, rhs)
            # For subtraction the carry is the complement of borrow.
            carry = (
                ins("setp.ge.u32", lhs, rhs, kind="p")
                if flipped
                else ins("setp.lt.u32", result, lhs, kind="p")
            )
            self.set_pred(flag, carry)
            if dst != 255:
                put(dst, result)
        elif op in (0x7210, 0x7810, 0x7A10, 0x7C10) and mod & ~0x38001FF == 0x7FE400:
            neg = op != 0x7810 and imm >> 31
            rhs = self.operand(op, imm & 0x7FFFFFFF if neg else imm)
            if neg:
                rhs = ins("not.b32", rhs)
            left = ins("not.b32", get(src)) if mod & 256 else get(src)
            partial = ins("add.u32", left, rhs)
            if extra != 255:
                partial = ins("add.u32", partial, get(extra))
            put(dst, ins("add.u32", partial, self.bit(mod >> 23 & 7)))
        elif op in (0x7210, 0x7A10, 0x7810, 0x7C10) and mod & ~0x380E9FF == 0x7E0400:
            lhs = ins("not.b32", get(src)) if mod & 256 else get(src)
            value = ins("add.u32", lhs, self.operand(op, imm))
            last = ins("not.b32", get(extra)) if mod & 0x800 else get(extra)
            value = ins("add.u32", value, last)
            for index in (mod >> 23 & 7, mod >> 13 & 7):
                value = ins("add.u32", value, self.bit(index))
            put(dst, value)
        elif op == 0x7624 and mod & ~0x3800000 == 0xE06FF and src == 255:
            acc = self.constant(imm & 0x7FFFFFFF)
            if imm >> 31:
                acc = ins("not.b32", acc)
            put(dst, ins("add.u32", acc, self.bit(mod >> 23 & 7)))
        elif op in (0x7224, 0x7824) and mod & ~0x38008FF == 0xE0600:
            value = ins("mul.lo.u32", get(src), self.operand(op, imm))
            acc = get(extra)
            if mod & 0x800:
                acc = ins("not.b32", acc)
            put(
                dst, ins("add.u32", ins("add.u32", value, acc), self.bit(mod >> 23 & 7))
            )
        elif (
            op == 0x720C and mod & ~0xE0000 == 0x3F053F0 and not dst and condition == 7
        ):
            self.set_pred(flag, ins("setp.ne.u32", get(src), get(imm), kind="p"))
        elif op in (0x720C, 0x7A0C, 0x780C, 0x7C0C) and mod & 0x100:
            require(not dst and condition == 7)
            rel = (mod >> 12) & 7
            require(
                1 <= rel <= 6
                and (
                    (mod & ~0xE7270) == 0x3F00100
                    or (mod & ~0x78E7270) == 0x700500
                    and (mod >> 23 & 7) < 7
                ),
                "Unsupported SASS extended comparison",
            )
            prior = self.pred(mod >> 4 & 7)
            lhs, rhs = get(src), self.operand(op, imm)
            eq = ins("setp.eq.u32", lhs, rhs, kind="p")
            if rel == 2:
                result = ins("and.pred", eq, prior, kind="p")
            elif rel == 5:
                result = ins("or.pred", ins("not.pred", eq, kind="p"), prior, kind="p")
            else:
                sign = "s32" if mod & 512 else "u32"
                strict = "lt" if rel < 4 else "gt"
                cmp = ins(f"setp.{strict}.{sign}", lhs, rhs, kind="p")
                tie = ins("and.pred", eq, prior, kind="p")
                result = ins("or.pred", cmp, tie, kind="p")
            if mod & 0x400:
                other = self.pred(mod >> 23 & 7)
                if mod & 0x4000000:
                    other = ins("not.pred", other, kind="p")
                result = ins("or.pred", result, other, kind="p")
            self.set_pred(flag, result)
        elif not src and (
            (op in (0x7312, 0x7B12, 0x7D12) and mod == 0x309000)
            or (op in (0x7306, 0x7B06, 0x7D06) and mod in (0x209000, 0x209400))
        ):
            # Round the unsigned integer toward +infinity. Compare
            # against the integer reconstructed from the nearest float.
            # Keep exactly 2^64 out of the inverse conversion.
            if op & 255 == 6:
                value = self.operand(op - 0x100, imm)
                if mod == 0x209400:
                    negative = ins("setp.lt.s32", value, 0, kind="p")
                    value = ins("abs.s32", value)
                x = ins("cvt.u64.u32", value, kind="d")
            elif op == 0x7D12:
                require(not imm % 2)
                x = self.join(self.uniform(imm), self.uniform(imm + 1))
            else:
                x = self.pair(imm) if op == 0x7312 else self.wide_arg(imm)
            nearest = ins("cvt.rn.f32.u64", x, kind="f")
            bits = ins("mov.b32", nearest)
            cap = ins("setp.ge.u32", bits, 0x5F800000, kind="p")
            safe = ins("selp.u32", 0, bits, cap)
            truncated = ins("cvt.rzi.u64.f32", ins("mov.b32", safe, kind="f"), kind="d")
            down = ins("setp.lt.u64", truncated, x, kind="p")
            increment = ins("selp.u32", 1, 0, down)
            if mod == 0x209400:
                up = ins("setp.gt.u64", truncated, x, kind="p")
                neg_delta = ins("selp.u32", 0x7FFFFFFF, 0x80000000, up)
                increment = ins("selp.u32", neg_delta, increment, negative)
            result = ins("add.u32", bits, increment)
            put(dst, ins("selp.u32", bits, result, cap))
        elif op == 0x7311 and not src and mod in (0x20D800, 0x20D900):
            require(dst % 2 == 0)
            f = ins("mov.b32", get(imm), kind="f")
            lo, hi = self.split(
                ins("cvt.rzi.s64.f32" if mod & 256 else "cvt.rzi.u64.f32", f, kind="d")
            )
            put(dst, lo)
            put(dst + 1, hi)
        elif op == 0x7E24 and src == 255 and mod == 0xF8E02FF and imm >> 31:
            put(dst, ins("neg.s32", self.uniform(imm & 0x7FFFFFFF)))
        elif op == 0x7E24 and src == 255 and mod == 0xF8E00FF:
            put(dst, self.uniform(imm))
        elif op == 0x7819 and mod >> 8 in (0x102, 0x106) and 0 < imm < 32:
            left = ins("shl.b32", get(extra), imm)
            right = ins("shr.u32", get(src), 32 - imm)
            put(dst, ins("or.b32", left, right))
        elif op == 0x7312 and not src and mod in (0x301400, 0x301000):
            f = ins(
                "cvt.rn.f32.s64" if mod == 0x301400 else "cvt.rn.f32.u64",
                self.pair(imm),
                kind="f",
            )
            put(dst, ins("mov.b32", f))
        else:
            return False
        return True
