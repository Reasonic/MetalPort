"""Translate a checked subset of NVIDIA textual PTX into the MetalPort LLVM IR.

The input is assembly, never forwarded to a shell, compiler driver or CUDA
runtime. Names are local to this reader. All address arithmetic starts at a
buffer argument and is checked again by the shared Metal backend.
"""

import os
import re
import stat
from functools import lru_cache

from ..runtime import Unsupported
from .frontend import from_llvm
from .ir import require

_LIMIT = 131072
_TYPES = {
    "u8": "i8",
    "s8": "i8",
    "b16": "i16",
    "u16": "i16",
    "s16": "i16",
    "u32": "i32",
    "s32": "i32",
    "b32": "i32",
    "f32": "float",
    "s64": "i64",
    "u64": "i64",
    "b64": "i64",
    "pred": "i1",
}
_IDENT = r"[a-zA-Z_$][a-zA-Z0-9_$]{0,511}"
_REG = r"%[A-Za-z]{1,8}[0-9]{1,4}"


def load(path):
    require(
        type(path) is str and path.endswith(".ptx") and "\0" not in path,
        "Expected a path to a textual .ptx file",
    )
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as f:
            info = os.fstat(fd)
            require(
                stat.S_ISREG(info.st_mode) and 0 < info.st_size <= _LIMIT,
                "Expected a small regular PTX file",
            )
            data = f.read(_LIMIT + 1)
            require(len(data) == info.st_size, "PTX file changed during import")
        return compile_module(data.decode("ascii"))
    except (OSError, UnicodeError) as exc:
        raise Unsupported("Cannot read textual PTX file") from exc


def parse(text):
    require(
        type(text) is str
        and text.isascii()
        and len(text) <= _LIMIT
        and "\0" not in text,
        "Invalid PTX text",
    )
    text = re.sub(r"//[^\n]*", "", text)
    header = re.fullmatch(
        rf"\s*\.version\s+(?:7\.[0-8]|8\.[0-5])\s+\.target\s+sm_(?:70|72|75|80|86|87|89|90)"
        rf"\s+\.address_size\s+64\s+(?:\.(?:weak|visible)\s+)?\.entry\s+({_IDENT})\s*"
        r"\(([^()]*)\)\s*\{([^{}]*)\}\s*",
        text,
    )
    require(header, "Expected one 64-bit PTX entry without external symbols")
    name, params, body = header.groups()
    args = {}
    for part in params.split(","):
        buf = re.fullmatch(
            rf"\s*\.param\s+\.align\s+4\s+\.b8\s+({_IDENT})\[(\d{{1,4}})\]\s*", part
        )
        if buf:
            size = int(buf[2])
            require(
                0 < size <= 256
                and size % 4 == 0
                and buf[1] not in args
                and len(args) < 64,
                "Unsupported PTX record",
            )
            args[buf[1]] = size
            continue
        m = re.fullmatch(rf"\s*\.param\s+\.(u32|u64|f32|u8)\s+({_IDENT})\s*", part)
        require(m and m[2] not in args and len(args) < 64, "Invalid PTX parameter")
        args[m[2]] = m[1]
    regs = {}
    ops = []
    labels = {}
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.fullmatch(
            r"\.reg\s+\.(b16|b32|b64|pred|f32)\s+(%[a-zA-Z]{1,8})<(\d{1,4})>;", line
        )
        if m:
            require(
                not ops and m[2] not in regs and 0 < int(m[3]) <= 2048,
                "Invalid PTX register bank",
            )
            regs[m[2]] = (_TYPES[m[1]], int(m[3]))
            continue
        if line == '.pragma "nounroll";':
            continue
        if re.fullmatch(_IDENT + ":", line):
            require(line[:-1] not in labels, "Duplicate PTX label")
            labels[line[:-1]] = len(ops)
            continue
        m = re.fullmatch(rf"(?:@(!?{_REG})\s+)?([a-z][a-z0-9.]*)(?:\s+([^;]+))?;", line)
        require(m and len(ops) < 1400, "Unsupported PTX instruction syntax")
        pred, opcode, operands = m.groups()
        values = [v.strip() for v in operands.split(",")] if operands else []
        require(not pred or opcode == "bra", "Unsupported predicated PTX instruction")
        ops.append((opcode, values, pred))
    require(
        ops and ops[-1] == ("ret", [], None) and len(labels) < 128,
        "Expected a terminating PTX kernel",
    )
    return name, args, regs, ops, labels


class Translator:
    def __init__(self, params, regs, ops, labels):
        self.ops = ops
        self.regs = regs
        self.labels = labels
        self.slots = {}
        self.lines = []
        self.intrinsics = {}
        self.params = params
        # Only an explicitly converted argument may become a device pointer.
        addresses = {
            v[1] for op, v, _ in ops if op == "cvta.to.global.u64" and len(v) == 2
        }
        pointers = {
            v[1][1:-1]
            for op, v, _ in ops
            if op == "ld.param.u64" and len(v) == 2 and v[0] in addresses
        }
        # Unreferenced .u64 parameters may be optional device pointers.
        used = {v[1] for op, v, _ in ops if op.startswith("ld.param.") and len(v) == 2}
        pointers.update(
            p for p, k in params.items() if k == "u64" and f"[{p}]" not in used
        )
        self.args = {
            p: ("ptr" if p in pointers or type(k) is int else _TYPES[k], f"%arg{i}")
            for i, (p, k) in enumerate(params.items())
        }

    def native(self, reg):
        m = re.fullmatch(r"(%[A-Za-z]{1,8})(\d{1,4})", reg)
        require(m and m[1] in self.regs, "Unknown PTX register")
        return self.regs[m[1]][0]

    def slot(self, reg, kind):
        m = re.fullmatch(r"(%[A-Za-z]{1,8})(\d{1,4})", reg)
        require(
            m and m[1] in self.regs and str(int(m[2])) == m[2], "Invalid PTX register"
        )
        dtype, count = self.regs[m[1]]
        require(
            int(m[2]) < count and (kind == dtype or kind == "ptr" and dtype == "i64"),
            "Mismatched PTX register type",
        )
        prev, addr = self.slots.setdefault(reg, (kind, f"%slot{len(self.slots)}"))
        require(prev == kind, "PTX register changes address space")
        return addr

    def emit(self, expr):
        name = f"%v{len(self.lines)}"
        self.lines.append(f"{name} = {expr}")
        return name

    def read(self, value, kind):
        if value.startswith("%"):
            addr = self.slot(value, kind)
            return self.emit(f"load {kind}, ptr {addr}")
        if kind == "float" and re.fullmatch("0[fF][0-9a-fA-F]{8}", value):
            return self.emit(f"bitcast i32 {int(value[2:], 16)} to float")
        require(
            kind in ("i16", "i32", "i64")
            and re.fullmatch(r"-?(?:0|[1-9]\d{0,19})", value),
            "Unsupported PTX literal",
        )
        n = int(value)
        width = int(kind[1:])
        require(-(1 << (width - 1)) <= n < 1 << width, "PTX constant overflow")
        return str(n)

    def call(self, fn, kind, argtypes, values):
        self.intrinsics[fn] = f"declare {kind} @{fn}({', '.join(argtypes)})"
        terms = ", ".join(
            f"{k} {self.read(v, k)}" for k, v in zip(argtypes, values, strict=True)
        )
        return self.emit(f"call {kind} @{fn}({terms})")

    def address(self, value):
        value = value.replace("+-", "-")
        m = re.fullmatch(rf"\[({_REG})([+-]\d{{1,9}})?\]", value)
        require(m, "Expected PTX global address")
        base = self.read(m[1], "ptr")
        if m[2]:
            return self.emit(f"getelementptr i8, ptr {base}, i64 {int(m[2])}")
        return base

    def value(self, op, v):
        k = _TYPES.get(op.split(".")[-1])
        require(k, "Unsupported PTX opcode " + op)
        if op in ("ld.param.s8", "ld.param.u8") and len(v) == 1:
            require(
                v[0].startswith("[")
                and v[0].endswith("]")
                and self.params.get(v[0][1:-1]) == "u8",
                "Expected byte parameter",
            )
            code = "sext" if op.endswith(".s8") else "zext"
            return "i16", self.emit(f"{code} i8 {self.args[v[0][1:-1]][1]} to i16")
        if op == "ld.global.u8" and len(v) == 1:
            byte = self.emit(f"load i8, ptr {self.address(v[0])}, align 1")
            return "i16", self.emit(f"zext i8 {byte} to i16")
        if op in ("ld.param.u64", "ld.param.u32", "ld.param.s32", "ld.param.f32"):
            require(len(v) == 1 and v[0].startswith("[") and v[0].endswith("]"))
            p = v[0][1:-1]
            field = re.fullmatch(rf"({_IDENT})(?:\+(\d{{1,3}}))?", p)
            if field and type(self.params.get(field[1])) is int:
                offset = int(field[2] or "0")
                require(
                    op == "ld.param.u32"
                    and offset % 4 == 0
                    and offset + 4 <= self.params[field[1]],
                    "Invalid PTX record field",
                )
                ptr = self.emit(
                    f"getelementptr i8, ptr {self.args[field[1]][1]}, i64 {offset}"
                )
                return "i32", self.emit(f"load i32, ptr {ptr}, align 4")
            require(
                p in self.args
                and op.replace(".s32", ".u32") == "ld.param." + self.params[p],
                "PTX argument type mismatch",
            )
            return self.args[p]
        if op == "cvta.to.global.u64" and len(v) == 1:
            return "ptr", self.read(v[0], "ptr")
        if (
            op
            in (
                "ld.global.f32",
                "ld.global.u32",
                "ld.global.s32",
                "ld.global.u64",
                "ld.global.s64",
                "ld.global.nc.f32",
                "ld.global.nc.u32",
            )
            and len(v) == 1
        ):
            return k, self.emit(
                f"load {k}, ptr {self.address(v[0])}, align {8 if k == 'i64' else 4}"
            )
        if (
            op in ("mov.u32", "mov.u64", "mov.s32", "mov.f32", "mov.b32", "mov.b64")
            and len(v) == 1
        ):
            if (
                op == "mov.b32"
                and v[0].startswith("%")
                and self.native(v[0]) == "float"
            ):
                return k, self.emit(f"bitcast float {self.read(v[0], 'float')} to i32")
            if op == "mov.u32" and v[0] == "WARP_SZ":
                return k, "32"
            axis = re.fullmatch(r"%(ctaid|nctaid|tid|ntid)\.([xyz])", v[0])
            if axis and k == "i32":
                return k, self.call("llvm.nvvm.read.ptx.sreg." + v[0][1:], k, [], [])
            return k, self.read(v[0], k)
        if op in ("mul.wide.s32", "mul.wide.u32") and len(v) == 2:
            cast = "sext" if op.endswith(".s32") else "zext"
            a, b = [self.emit(f"{cast} i32 {self.read(x, 'i32')} to i64") for x in v]
            return "i64", self.emit(f"mul i64 {a}, {b}")
        if op in ("add.s64", "add.u64") and len(v) == 2:
            kinds = [self.slots.get(x, (None,))[0] for x in v]
            if "ptr" in kinds:
                i = kinds.index("ptr")
                a = self.read(v[i], "ptr")
                b = self.read(v[1 - i], "i64")
                return "ptr", self.emit(f"getelementptr i8, ptr {a}, i64 {b}")
        m = re.fullmatch(r"(add|sub|mul\.lo|mad\.lo|div|rem)\.([su])(32|64)", op)
        if m and len(v) == (3 if m[1] == "mad.lo" else 2):
            a, b, *c = [self.read(x, k) for x in v]
            code = m[1].split(".")[0]
            if code in ("div", "rem"):
                code = m[2] + code
            if code == "mad":
                a, b = self.emit(f"mul {k} {a}, {b}"), c[0]
                code = "add"
            return k, self.emit(f"{code} {k} {a}, {b}")
        if re.fullmatch(r"(?:and|or|xor|not)\.(?:b32|b64|pred)", op):
            code = op.split(".")[0]
            require(len(v) == (1 if code == "not" else 2))
            a = self.read(v[0], k)
            if code == "not":
                return k, self.emit(f"xor {k} {a}, -1")
            return k, self.emit(f"{code} {k} {a}, {self.read(v[1], k)}")
        if (
            op in ("shl.b32", "shl.b64", "shr.u32", "shr.u64", "shr.s32", "shr.s64")
            and len(v) == 2
        ):
            require(
                v[1].isdigit() and len(v[1]) <= 2 and int(v[1]) < int(k[1:]),
                "Unsupported PTX shift",
            )
            code = "shl" if op.startswith("shl") else "ashr" if ".s" in op else "lshr"
            return k, self.emit(f"{code} {k} {self.read(v[0], k)}, {int(v[1])}")
        casts = {
            "cvt.s64.s32": ("sext", "i32", "i64"),
            "cvt.u64.u32": ("zext", "i32", "i64"),
            "cvt.u32.u64": ("trunc", "i64", "i32"),
            "cvt.rn.f32.s32": ("sitofp", "i32", "float"),
            "cvt.rn.f32.u32": ("uitofp", "i32", "float"),
        }
        if op in casts and len(v) == 1:
            code, t, d = casts[op]
            return d, self.emit(f"{code} {t} {self.read(v[0], t)} to {d}")
        if op == "cvt.rzi.s32.f32" and len(v) == 1:
            return "i32", self.emit(f"fptosi float {self.read(v[0], 'float')} to i32")
        if op == "cvt.rzi.f32.f32" and len(v) == 1:
            return k, self.call("llvm.trunc.f32", k, [k], v)
        if op == "fma.rm.f32" and len(v) == 3:
            return k, self.call("llvm.nvvm.fma.rm.f", k, [k, k, k], v)
        if op == "rcp.rn.f32" and len(v) == 1:
            return k, self.emit(f"fdiv float 1.0, {self.read(v[0], k)}")
        if op == "cvt.sat.f32.f32" and len(v) == 1:
            lo = self.call("llvm.maxnum.f32", k, [k, k], [v[0], "0f00000000"])
            self.intrinsics["llvm.minnum.f32"] = (
                "declare float @llvm.minnum.f32(float, float)"
            )
            return k, self.emit(f"call float @llvm.minnum.f32(float {lo}, float 1.0)")
        if op in ("min.f32", "max.f32") and len(v) == 2:
            return k, self.call("llvm." + op[:3] + "num.f32", k, [k, k], v)
        if op in ("add.f32", "sub.f32", "mul.f32", "div.rn.f32") and len(v) == 2:
            code = "f" + op.split(".")[0]
            a, b = [self.read(x, k) for x in v]
            return k, self.emit(f"{code} {k} {a}, {b}")
        if op in ("neg.s32", "neg.s64") and len(v) == 1:
            return k, self.emit(f"sub {k} 0, {self.read(v[0], k)}")
        m = re.fullmatch(r"(min|max)\.([su])(32|64)", op)
        if m and len(v) == 2:
            a, b = [self.read(x, k) for x in v]
            cmp = m[2] + ("lt" if m[1] == "min" else "gt")
            test = self.emit(f"icmp {cmp} {k} {a}, {b}")
            return k, self.emit(f"select i1 {test}, {k} {a}, {k} {b}")
        if op == "neg.f32" and len(v) == 1:
            return k, self.emit(f"fneg float {self.read(v[0], k)}")
        if op in ("fma.rn.f32", "abs.f32", "sqrt.rn.f32") and len(v) == (
            3 if op.startswith("fma") else 1
        ):
            fn = {"fma.rn.f32": "fma", "abs.f32": "fabs", "sqrt.rn.f32": "sqrt"}[op]
            return k, self.call("llvm." + fn + ".f32", k, [k] * len(v), v)
        m = re.fullmatch(
            r"setp\.((?:eq|ne|lt|le|gt|ge)u?)\.([su]16|[su]32|[su]64|f32)", op
        )
        if m and len(v) == 2:
            pred = m[1]
            if k == "float":
                code = "fcmp " + ("u" if pred.endswith("u") else "o") + pred[:2]
            elif pred.endswith("u"):
                raise Unsupported("Invalid PTX comparison")
            else:
                code = "icmp " + ("" if pred in ("eq", "ne") else m[2][0]) + pred
            a, b = [self.read(x, k) for x in v]
            return "i1", self.emit(f"{code} {k} {a}, {b}")
        if re.fullmatch(r"selp\.(?:f32|[sub]32|[sub]64)", op) and len(v) == 3:
            a, b = [self.read(x, k) for x in v[:2]]
            return k, self.emit(f"select i1 {self.read(v[2], 'i1')}, {k} {a}, {k} {b}")
        if op == "atom.global.add.f32" and len(v) == 2:
            addr = self.address(v[0])
            return k, self.emit(
                f"atomicrmw fadd ptr {addr}, float {self.read(v[1], k)} monotonic"
            )
        raise Unsupported("Unsupported PTX opcode " + op[:64])

    def verify_flow(self):
        # Definite assignment on every incoming edge, including loops. LLVM
        # promotion is allowed to simplify undef, so check before promotion.
        incoming = {0: 0}
        numbers = {}

        def bit(reg):
            return 1 << numbers.setdefault(reg, len(numbers))

        pending = [0]
        while pending:
            i = pending.pop()
            defined = incoming[i]
            op, v, pred = self.ops[i]
            if op == "ret":
                require(not v)
                continue
            require(v, "Empty PTX instruction")
            if op in ("bra", "bra.uni"):
                require(len(v) == 1 and v[0] in self.labels, "Unknown PTX label")
                edges = [self.labels[v[0]]]
                uses = []
                if pred:
                    edges.append(i + 1)
                    uses = [pred.lstrip("!")]
            else:
                edges = [i + 1]
                uses = v if op.startswith("st.") else v[1:]
            for operand in uses:
                for r in re.findall(_REG, operand):
                    require(defined & bit(r), "Uninitialized PTX register")
            if op not in ("bra", "bra.uni") and not op.startswith("st."):
                defined |= bit(v[0])
            for j in edges:
                require(j < len(self.ops), "Missing PTX return")
                common = incoming.get(j, defined) & defined
                if incoming.get(j) != common:
                    incoming[j] = common
                    pending.append(j)
        require(len(incoming) == len(self.ops), "Unreachable PTX instructions")

    def llvm(self):
        self.verify_flow()
        starts = {0, *self.labels.values()}
        for i, (op, _, _) in enumerate(self.ops[:-1]):
            if op in ("bra", "bra.uni", "ret"):
                starts.add(i + 1)
        require(len(starts) <= 220, "Too many PTX blocks")
        terminated = True
        for i, (op, v, pred) in enumerate(self.ops):
            if i in starts:
                if not terminated:
                    self.lines.append(f"br label %bb{i}")
                self.lines.append(f"bb{i}:")
            terminated = op in ("bra", "bra.uni", "ret")
            if op == "ret":
                self.lines.append("ret void")
            elif op in ("bra", "bra.uni"):
                target = self.labels[v[0]]
                if pred:
                    first, second = target, i + 1
                    if pred.startswith("!"):
                        first, second = second, first
                    cond = self.read(pred.lstrip("!"), "i1")
                    self.lines.append(
                        f"br i1 {cond}, label %bb{first}, label %bb{second}"
                    )
                else:
                    self.lines.append(f"br label %bb{target}")
            elif op == "st.global.u8":
                require(len(v) == 2)
                byte = self.emit(f"trunc i16 {self.read(v[1], 'i16')} to i8")
                self.lines.append(f"store i8 {byte}, ptr {self.address(v[0])}, align 1")
            elif op in ("st.global.f32", "st.global.u32", "st.global.s32"):
                require(len(v) == 2)
                k = _TYPES[op.split(".")[-1]]
                val = self.read(v[1], k)
                addr = self.address(v[0])
                self.lines.append(
                    f"store {k} {val}, ptr {addr}, align {8 if k == 'i64' else 4}"
                )
            else:
                kind, val = self.value(op, v[1:])
                if op == "mov.b32" and self.native(v[0]) == "float":
                    val = self.emit(f"bitcast i32 {val} to float")
                    kind = "float"
                if (
                    op
                    in (
                        "ld.global.s32",
                        "ld.global.u32",
                        "ld.param.s32",
                        "ld.param.u32",
                    )
                    and self.native(v[0]) == "i64"
                ):
                    cast = "sext" if op.endswith(".s32") else "zext"
                    val = self.emit(f"{cast} i32 {val} to i64")
                    kind = "i64"
                self.lines.append(f"store {kind} {val}, ptr {self.slot(v[0], kind)}")
        params = ", ".join(k + " " + name for k, name in self.args.values())
        return "\n".join(
            [
                *self.intrinsics.values(),
                f"define ptx_kernel void @entry({params}) {{",
                *(f"{s} = alloca {k}" for k, s in self.slots.values()),
                "br label %bb0",
                *self.lines,
                "}",
            ]
        )


def compile_module(text):
    require(type(text) is str and len(text) <= _LIMIT, "Expected PTX text")
    return _compile(text)


@lru_cache(maxsize=32)
def _compile(text):
    try:
        from llvmlite import binding as llvm
    except ImportError as exc:
        raise Unsupported("Install metalport[compiler] to load PTX") from exc
    name, *args = parse(text)
    ir = Translator(*args).llvm()
    try:
        with llvm.create_context() as ctx, llvm.parse_assembly(ir, context=ctx) as mod:
            mod.verify()
            with (
                llvm.create_pipeline_tuning_options(speed_level=1) as tuning,
                llvm.create_pass_builder(None, tuning) as builder,
                llvm.create_new_module_pass_manager() as pm,
            ):
                pm.add_sroa_pass()
                pm.run(mod, builder)
            mod.verify()
            ssa = str(mod)
    except RuntimeError as exc:
        raise Unsupported("Could not verify PTX control flow") from exc
    require(
        not re.search(r"\b(?:undef|poison|alloca)\b", ssa), "Unresolved PTX register"
    )
    kernel = from_llvm(ssa, "entry")
    if "ld.global.nc." in text:
        require(
            all(role != "inout" for role, _ in kernel.parameters),
            "Noncoherent read from writable storage",
        )
    sizes = {j: size for j, size in enumerate(args[0].values()) if type(size) is int}
    return name, kernel, tuple(sizes.items())
