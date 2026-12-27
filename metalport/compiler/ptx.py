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
# Keep flush-to-zero spellings separate from the regular float path.
_APPROX = {
    "ex2.approx.ftz.f32": "llvm.nvvm.ex2.approx.ftz.f",
    "ex2.approx.f32": "llvm.exp2.f32",
    "lg2.approx.f32": "llvm.log2.f32",
    "sin.approx.f32": "llvm.sin.f32",
    "cos.approx.f32": "llvm.cos.f32",
    "tanh.approx.f32": "llvm.tanh.f32",
    "rsqrt.approx.ftz.f32": "llvm.nvvm.rsqrt.approx.ftz.f",
    "sqrt.approx.ftz.f32": "llvm.nvvm.sqrt.approx.ftz.f",
    "rsqrt.approx.f32": "llvm.nvvm.rsqrt.approx.f",
    "rcp.approx.ftz.f32": "llvm.nvvm.rcp.approx.ftz.f",
}
_HEADER = (
    r"\s*\.version\s+(?:(?:7\.[0-8]|8\.[0-5])\s+\.target\s+sm_(?:70|72|75|80|86|87|89|90)"
    r"|8\.7\s+\.target\s+sm_(?:100|101|120))"
    r"\s+\.address_size\s+64\s+"
)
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
    "f64": "double",
    "s64": "i64",
    "u64": "i64",
    "b64": "i64",
    "pred": "i1",
}
_IDENT = r"[a-zA-Z_$][a-zA-Z0-9_$]{0,511}"
_REG = r"%[A-Za-z]{1,8}[0-9]{1,4}"


def _read(path, *, multiple=False):
    from . import fatbin

    require(
        type(path) is str
        and path.endswith((".ptx", ".fatbin", ".cubin"))
        and "\0" not in path,
        "Expected a .ptx, .fatbin or .cubin path",
    )
    limit = _LIMIT if path.endswith(".ptx") else fatbin.LIMIT
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as f:
            info = os.fstat(fd)
            require(
                stat.S_ISREG(info.st_mode) and 0 < info.st_size <= limit,
                "Expected a bounded regular module file",
            )
            data = f.read(limit + 1)
            require(len(data) == info.st_size, "Module file changed during import")
        kind = "ptx"
        if path.endswith(".fatbin"):
            kind, data = fatbin.unpack(data, _LIMIT)
        elif path.endswith(".cubin"):
            kind = "cubin"
        if kind == "cubin":
            from .sass import translate

            if multiple:
                from .sass_module import images

                entries = images(data)
                if entries is not None:
                    return "sass", entries
            return "sass", translate(data)
        return ("fatbin_ptx" if path.endswith(".fatbin") else "ptx"), data.decode(
            "ascii"
        )
    except (OSError, UnicodeError) as exc:
        raise Unsupported("Cannot read module file") from exc


def load(path):
    kind, text = _read(path)
    return _compile(text, True) if kind == "sass" else compile_module(text)


def load_entries(path):
    return load_image(path)[1]


def load_image(path):
    kind, raw = _read(path, multiple=True)
    if kind == "sass" and isinstance(raw, list):
        return kind, tuple(_compile(entry, True) for entry in raw)
    return kind, (_compile(raw, True),) if kind == "sass" else _entries(raw)


def _link_header(header):
    """Link immutable u32 constants and single-expression register functions.

    Every symbol is resolved inside this PTX module. No pointer arguments,
    user-supplied relocation offsets or implicit functions are accepted.
    """
    prefix = re.match(_HEADER, header)
    require(prefix, "Invalid module header")
    pos = prefix.end()
    symbols = set()
    constants = {}
    functions = {}
    shared = []
    while pos < len(header):
        region = re.compile(
            rf"\.extern\s+\.shared\s+\.align\s+(4|8|16)\s+\.b8\s+({_IDENT})\[\];\s*"
        ).match(header, pos)
        value = re.compile(
            rf"\.const\s+\.align\s+4\s+\.u32\s+({_IDENT})\s*=\s*([0-9]{{1,10}});\s*"
        ).match(header, pos)
        if region:
            name = region[2]
            require(not shared, "Multiple extern shared buffers")
            shared.append(f".extern .shared .align {region[1]} .b8 {name}[];\n")
            pos = region.end()
        elif value:
            name = value[1]
            require(int(value[2]) < 2**32, "Out-of-range PTX constant")
            constants[name] = str(int(value[2]))
            pos = value.end()
        else:
            function = re.compile(
                rf"\.func\s*\(\.reg\s+\.b32\s+({_IDENT})\)\s+({_IDENT})\s*\(\.reg\s+\.b32\s+({_IDENT})\)\s*"
                rf"\{{\s*\.reg\s+\.b32\s+({_IDENT});\s*ld\.const\.u32\s+\4,\s*\[({_IDENT})\];\s*"
                r"(add\.u32|sub\.u32|xor\.b32|mul\.lo\.u32)\s+\1,\s*\3,\s*\4;\s*ret;\s*\}\s*"
            ).match(header, pos)
            require(function, "Unsupported PTX module declaration")
            result, name, arg, tmp, symbol, op = function.groups()
            require(
                len({result, name, arg, tmp, symbol}) == 5 and symbol in constants,
                "Invalid register helper",
            )
            functions[name] = (op, constants[symbol])
            pos = function.end()
        require(
            name not in symbols and len(symbols) < 32,
            "Duplicate or excessive PTX symbols",
        )
        symbols.add(name)
    return prefix[0] + "".join(shared), symbols, functions


def _link_body(body, functions, symbols):
    def inline(call):
        dest, name, source = call.groups()
        require(name in functions, "Unresolved PTX call")
        op, value = functions[name]
        return f"{op} {dest}, {source}, {value};"

    # Avoid ambiguous binding when an entry parameter shadows a module symbol.
    for name in symbols:
        require(
            not re.search(rf"\.param\b[^,()]*\s{re.escape(name)}\s*[,)]", body),
            "PTX symbol shadowing",
        )
    return re.sub(
        rf"(?m)^[ \t]*call\.uni\s+\(({_REG})\),\s*({_IDENT}),\s*\(({_REG})\);[ \t]*$",
        inline,
        body,
    )


def _entries(raw):
    """Compile independent entries transactionally under one PTX header.

    A module may share immutable constants and pure register helpers.
    Local labels and registers belong to the containing kernel.
    The single-entry verifier checks every byte between entry boundaries.
    """
    require("\0" not in raw, "Invalid PTX text")
    text = re.sub(r"//[^\n]*", "", raw)
    starts = list(re.finditer(r"(?m)^[ \t]*(?:\.(?:weak|visible)\s+)?\.entry\s+", text))
    if len(starts) < 2:
        return (compile_module(raw),)
    require(len(starts) <= 64, "Too many PTX entry points")
    header = text[: starts[0].start()]
    header, symbols, functions = _link_header(header)
    entries = []
    names = symbols.copy()
    offsets = [m.start() for m in starts] + [len(text)]
    for start, stop in zip(offsets, offsets[1:]):
        body = text[start:stop].rstrip()
        depth = 0
        for i, ch in enumerate(body):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                require(
                    depth > 0 or (depth == 0 and i == len(body) - 1),
                    "Unexpected text between PTX entries",
                )
        require(depth == 0, "Unbalanced PTX entry")
        entry = compile_module(header + _link_body(body, functions, symbols))
        require(entry[0] not in names, "Duplicate PTX entry")
        entries.append(entry)
        names.add(entry[0])
    return tuple(entries)


def _vectors(text):
    """Split vector transfers before parsing. Operands cannot alias the
    address register, and stores retain transactional output staging."""

    def fields(m):
        count, names, name, base = m.groups()
        values = [v.strip() for v in names.split(",")]
        require(len(values) == len(set(values)) == int(count))
        return "\n".join(
            f"ld.param.u32 {reg}, [{name}+{int(base or 0) + 4 * j}];"
            for j, reg in enumerate(values)
        )

    text = re.sub(
        rf"(?m)^[ \t]*ld\.param\.v([24])\.u32\s+\{{\s*({_REG}(?:\s*,\s*{_REG}){{1,3}})\s*\}}\s*,\s*\[({_IDENT})(?:\+(\d{{1,3}}))?\];[ \t]*$",
        fields,
        text,
    )

    def split(m):
        op, space, cache, count, kind, terms = m.groups()
        # Do not accept a missing brace or an arbitrary scalar list.
        vec = rf"\{{\s*{_REG}(?:\s*,\s*{_REG}){{{int(count) - 1}}}\s*\}}"
        loc = rf"\[{_REG}(?:[+-]\d{{1,8}})?\]"
        pattern = vec + r"\s*,\s*" + loc if op == "ld" else loc + r"\s*,\s*" + vec
        require(re.fullmatch(pattern, terms.strip()), "Malformed PTX vector")
        parts = terms.replace("{", "").replace("}", "").split(",")
        parts = [p.strip() for p in parts]
        load = op == "ld"
        address = parts.pop(-1 if load else 0)
        require(len(parts) == int(count) and (not cache or load and space == "global"))
        a = re.fullmatch(rf"\[({_REG})([+-]\d{{1,8}})?\]", address)
        require(a and all(re.fullmatch(_REG, p) for p in parts))
        if load:
            require(a[1] not in parts and len(set(parts)) == len(parts))
        suffix = cache or ""
        out = []
        for j, reg in enumerate(parts):
            pos = int(a[2] or 0) + j * (1 if kind.endswith("8") else 4)
            addr = f"[{a[1]}{pos:+d}]"
            pair = (reg, addr) if load else (addr, reg)
            out.append(f"{op}.{space}{suffix}.{kind} {', '.join(pair)};")
        return "\n".join(out)

    return re.sub(
        r"(?m)^[ \t]*(ld|st)\.(global|shared)(\.nc|\.cg)?\.v([24])\.(u32|f32|s8|u8)[ \t]+([^;\n]+);[ \t]*$",
        split,
        text,
    )


def _assertions(text):
    """Recognize the NVRTC assertion ABI. Keep the failing control path
    and replace the diagnostic call with a transactional launch failure."""
    if "__assertfail" not in text:
        return text
    types = ("64", "64", "32", "64", "64")
    signature = r"\s*,\s*".join(
        rf"\.param\s+\.b{width}\s+__assertfail_param_{j}"
        for j, width in enumerate(types)
    )
    text, n = re.subn(
        r"\.extern\s+\.func\s+__assertfail\s*\(\s*" + signature + r"\s*\)\s*;", "", text
    )
    require(n == 1, "Unsupported PTX assertion ABI")
    strings = set()

    def string(m):
        name, size, values = m.groups()
        parts = values.split(",")
        require(all(1 <= len(v.strip()) <= 3 for v in parts))
        data = [int(v) for v in parts]
        require(len(data) + 1 == int(size) and max(data) < 256 and name not in strings)
        strings.add(name)
        return ""

    text = re.sub(
        r"(?m)^\.global\s+\.align\s+1\s+\.b8\s+(\$str(?:\$\d+)?|__unnamed_\d+)\[(\d{1,5})\]\s*=\s*\{([\d, ]+)\};",
        string,
        text,
    )

    def trap(m):
        require(all(m[key] in strings for key in ("msg", "file", "func")))
        return "trap;"

    seq = ""
    for key in ("msg", "file", "func"):
        seq += rf"mov\.u64\s+(?P<{key}reg>{_REG}),\s*(?P<{key}>{_IDENT});\s*cvta\.global\.u64\s+(?P<{key}ptr>{_REG}),\s*(?P={key}reg);\s*"
    seq += r"\{\s*(?:\.reg\s+\.b32\s+temp_param_reg;\s*)?"
    for j, (width, value) in enumerate(
        zip(types, ["(?P=msgptr)", "(?P=fileptr)", r"\d+", "(?P=funcptr)", "1"])
    ):
        seq += rf"\.param\s+\.b{width}\s+param{j};\s*st\.param\.b{width}\s+\[param{j}\+0\],\s*{value};\s*"
    seq += r"call\.uni\s+__assertfail,\s*\(\s*param0,\s*param1,\s*param2,\s*param3,\s*param4\s*\);\s*\}"
    text, n = re.subn(seq, trap, text)
    require(n > 0 and "__assertfail" not in text, "Unsupported assertion call")
    return text


def parse(text, *, lifted=False):
    require(
        type(text) is str
        and text.isascii()
        and len(text) <= (5 * _LIMIT if lifted else _LIMIT)
        and "\0" not in text,
        "Invalid PTX text",
    )
    text = re.sub(r"//[^\n]*", "", text)
    require(
        not re.search(r"\b(?:unpack\.(?:high|low)\.b32|pack\.b64)\b", text),
        "Reserved internal PTX operation",
    )

    # NVRTC scopes the discarded half of a bitwise split in a private
    # block. Require exactly one move and a dead temporary.
    def unpack(m):
        lo, hi, src = m.groups()
        require((lo == "%temp") != (hi == "%temp"))
        part = "high" if lo == "%temp" else "low"
        return f"unpack.{part}.b32 {hi if lo == '%temp' else lo}, {src};"

    text = re.sub(
        rf"\{{\s*\.reg\s+\.b32\s+%temp;\s*mov\.b64\s+\{{(%temp|{_REG}),\s*(%temp|{_REG})\}},\s*({_REG});\s*\}}",
        unpack,
        text,
    )
    text = re.sub(
        rf"mov\.b64\s+({_REG}),\s*\{{({_REG}),\s*({_REG})\}};",
        r"pack.b64 \1, \2, \3;",
        text,
    )
    text = re.sub(
        rf"mov\.b64\s+\{{_,\s*({_REG})\}},\s*({_REG});",
        r"unpack.high.b32 \1, \2;",
        text,
    )
    text = re.sub(
        rf"mov\.b64\s+\{{({_REG}),\s*_\}},\s*({_REG});", r"unpack.low.b32 \1, \2;", text
    )
    # NVRTC 12.8 prints negative byte offsets as [reg+-n].
    text = re.sub(rf"\[({_REG})\+-(\d{{1,8}})\]", r"[\1-\2]", text)

    # Drop only a private byte symbol with no reference in the module.
    # Any actual access to static device memory still needs relocation.
    def unused_byte(m):
        require(text.count(m[1]) == 1, "Referenced static CUDA allocation")
        return ""

    text = re.sub(
        rf"(?m)^\.global\s+\.align\s+1\s+\.u8\s+({_IDENT});[ \t]*$", unused_byte, text
    )
    text = _vectors(_assertions(text))
    tables = {}
    frames = {}

    def table(m):
        name, n, values = m.groups()
        parts = values.split(",")
        require(
            name not in tables
            and 0 < int(n) <= 2048
            and len(parts) == int(n)
            and len(parts) % 4 == 0
        )
        require(all(1 <= len(v.strip()) <= 3 and int(v) < 256 for v in parts))
        raw = bytes(map(int, parts))
        tables[name] = [
            int.from_bytes(raw[j : j + 4], "little") for j in range(0, len(raw), 4)
        ]
        return ""

    text = re.sub(
        r"(?m)^\.global\s+\.align\s+4\s+\.b8\s+("
        + _IDENT
        + r")\[(\d{1,4})\]\s*=\s*\{([\d, ]+)\};",
        table,
        text,
    )

    def frame(m):
        name, n = m.groups()
        require(name not in frames and 0 < int(n) <= 4096 and int(n) % 4 == 0)
        frames[name] = int(n) // 4
        return ""

    text = re.sub(
        r"(?m)^[ \t]*\.local\s+\.align\s+4\s+\.b8\s+(" + _IDENT + r")\[(\d{1,4})\];",
        frame,
        text,
    )
    if frames:
        require("%Stack" not in text and sum(frames.values()) <= 4096)
        text = re.sub(r"\.reg\s+\.b64\s+%SP(L?);", r".reg .b64 %Stack\1<1>;", text)
        text = re.sub(r"%SP(L?)\b", r"%Stack\g<1>0", text)
    shared = {}

    def region(m):
        external, align, scalar, name, size = m.groups()
        require(name not in shared and len(shared) < 16)
        require(
            (external and size == "" and scalar == "b8")
            or (
                not external
                and (
                    size is None
                    and scalar == "u32"
                    or size
                    and 0 < int(size) <= 65536
                    and scalar == "b8"
                )
            ),
            "Unsupported PTX shared declaration",
        )
        shared[name] = (int(size or (0 if external else 4)), int(align))
        return ""

    text = re.sub(
        r"(?m)^[ \t]*(\.extern\s+)?\.shared\s+\.align\s+(4|8|16)\s+\.(b8|u32)\s+("
        + _IDENT
        + r")(?:\[(\d{0,5})\])?;[ \t]*$",
        region,
        text,
    )
    header = re.fullmatch(
        _HEADER + rf"(?:\.(?:weak|visible)\s+)?\.entry\s+({_IDENT})\s*"
        r"\(([^()]*)\)\s*\{([^{}]*)\}\s*",
        text,
    )
    require(header, "Expected one 64-bit PTX entry without external symbols")
    name, params, body = header.groups()
    args = {}
    for part in params.split(","):
        buf = re.fullmatch(
            rf"\s*\.param\s+\.align\s+(?:4|8)\s+\.b8\s+({_IDENT})\[(\d{{1,4}})\]\s*",
            part,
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
        m = re.fullmatch(rf"\s*\.param\s+\.(u32|u64|f32|f64|u8)\s+({_IDENT})\s*", part)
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
            r"\.reg\s+\.(b16|b32|b64|pred|f32|f64)\s+(%[a-zA-Z]{1,8})<(\d{1,4})>;", line
        )
        if m:
            require(
                not ops
                and m[2] not in regs
                and 0 < int(m[3]) <= (8192 if lifted else 2048),
                "Invalid PTX register bank",
            )
            regs[m[2]] = (_TYPES[m[1]], int(m[3]))
            continue
        if line == '.pragma "nounroll";' or re.fullmatch(
            r'\.pragma "used_bytes_mask [0-9]{1,10}";', line
        ):
            continue
        if re.fullmatch(_IDENT + ":", line):
            require(line[:-1] not in labels, "Duplicate PTX label")
            labels[line[:-1]] = len(ops)
            continue
        m = re.fullmatch(rf"(?:@(!?{_REG})\s+)?([a-z][a-z0-9.]*)(?:\s+([^;]+))?;", line)
        require(
            m and len(ops) < (20000 if lifted else 4608),
            "Unsupported PTX instruction syntax",
        )
        pred, opcode, operands = m.groups()
        values = [v.strip() for v in operands.split(",")] if operands else []
        require(not pred or opcode == "bra", "Unsupported predicated PTX instruction")
        ops.append((opcode, values, pred))
    require(
        ops and ("ret", [], None) in ops and len(labels) < (768 if lifted else 128),
        "Expected a terminating PTX kernel",
    )
    require(not shared.keys() & (args.keys() | labels.keys()))
    require(
        len(tables.keys() | frames.keys() | shared.keys() | args.keys())
        == len(tables) + len(frames) + len(shared) + len(args)
    )
    # NVRTC can leave the low half undefined when an immediately
    # discarded pack is read exclusively by an upper-half shift.
    uses = {}
    for j, (op, v, _) in enumerate(ops):
        for r in re.findall(_REG, " ".join(v)):
            uses.setdefault(r, []).append(j)
    for j, (op, v, _) in enumerate(ops):
        if op == "pack.b64" and len(v) == 3 and len(uses.get(v[0], ())) == 2:
            target, low, high = v
            first, last = uses[target]
            if (
                first == j
                and last > j
                and ops[last][0] == "shr.u64"
                and ops[last][1][1:] == [target, "32"]
            ):
                found = re.fullmatch(r"(%[A-Za-z]+)([0-9]+)", low)
                require(
                    found
                    and found[1] in regs
                    and regs[found[1]][0] == "i32"
                    and int(found[2]) < regs[found[1]][1]
                )
                ops[j] = ("cvt.u64.u32", [target, high], None)
                ops[last] = ("mov.u64", [ops[last][1][0], target], None)
    return name, args, regs, ops, labels, shared, tables, frames


class Translator:
    lifted = False

    def __init__(
        self, params, regs, ops, labels, shared, tables, frames, *, words=False
    ):
        self.words = words
        self.nc = set()
        self.shared = {}
        self.shared_regs = set()
        self.globals = []
        self.static = {}
        self.stack = {}
        self.private_regs = set()
        for j, (name, values) in enumerate(tables.items()):
            words_text = ", ".join(f"i32 {value}" for value in values)
            self.globals.append(
                f"@lut{j} = private constant [{len(values)} x i32] [{words_text}], align 4"
            )
            self.static[name] = f"@lut{j}"
        for j, (name, n) in enumerate(frames.items()):
            self.stack[name] = (f"%frame{j}", n)
        byte = any(op.endswith(".u8") and ".shared." in op for op, _, _ in ops)
        fp = any(op.endswith(".f32") and ".shared." in op for op, _, _ in ops)
        for j, (name, (size, align)) in enumerate(shared.items()):
            require(
                not byte
                or all(op.endswith(".u8") for op, _, _ in ops if ".shared." in op)
            )
            require(byte or size % 4 == 0)
            dtype = "i8" if byte else "float" if fp else "i32"
            kind = "internal" if size else "external"
            init = " undef" if size else ""
            count = size if byte else size // 4
            self.globals.append(
                f"@sh{j} = {kind} addrspace(3) global [{count} x {dtype}]{init}, align {align}"
            )
            self.shared[name] = f"addrspacecast (ptr addrspace(3) @sh{j} to ptr)"
        self.byte_dynamic = byte and any(not size for size, _ in shared.values())
        self.ops = ops
        self.regs = regs
        self.labels = labels
        self.slots = {}
        self.lines = []
        self.intrinsics = {}
        self.params = params
        # Recover pointer arguments from conversions and checked uses below.
        addresses = {
            v[1] for op, v, _ in ops if op == "cvta.to.global.u64" and len(v) == 2
        }
        # A select or move can carry the original address to cvta. Never
        # infer a pointer from a literal or reconstruct one from integer bits.
        for _ in range(len(ops)):
            prior = len(addresses)
            for op, v, _ in reversed(ops):
                if not v or v[0] not in addresses:
                    continue
                if op in ("mov.u64", "mov.b64") and len(v) == 2:
                    addresses.add(v[1])
                if op in ("selp.u64", "selp.b64") and len(v) == 4:
                    addresses.update(v[1:3])
            if len(addresses) == prior:
                break
        # Global loads and stores can omit cvta. Accept an affine offset
        # from one unambiguous 64-bit parameter, with a single definition.
        defs = {}
        for op, v, _ in ops:
            if v and not op.startswith(("st.", "red.", "bra")):
                defs[v[0]] = (op, v[1:]) if v[0] not in defs else None
        for op, v, _ in ops:
            if not op.startswith(("ld.global.", "st.global.")) or len(v) != 2:
                continue
            m = re.match(
                rf"\[({_REG})(?=\]|[ +\-])", v[0 if op.startswith("st.") else 1]
            )
            instr = defs.get(m[1]) if m else None
            if instr and instr[0] == "ld.param.u64":
                addresses.add(m[1])
            if (
                instr
                and instr[0] in ("add.s64", "add.u64")
                and not addresses.intersection(instr[1])
            ):
                bases = [
                    x for x in instr[1] if defs.get(x) and defs[x][0] == "ld.param.u64"
                ]
                if len(bases) == 1:
                    addresses.add(bases[0])
        # Export offsets only for a direct base plus a word-scaled
        # offset. Launches require an OffsetTable tied to the FP32 base.
        self.table_values = set()
        for op, v, _ in ops:
            if op != "st.global.u64" or len(v) != 2:
                continue
            add = defs.get(v[1])
            if not add or add[0] not in ("add.s64", "add.u64") or len(add[1]) != 2:
                continue
            for base, offset in (add[1], add[1][::-1]):
                scale = defs.get(offset)
                if (
                    defs.get(base)
                    and defs[base][0] == "ld.param.u64"
                    and scale
                    and scale[0] == "shl.b64"
                    and scale[1][-1:] == ["2"]
                ):
                    addresses.add(base)
                    self.table_values.add(v[1])
        self.addresses = addresses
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
            p: ("ptr" if p in pointers or type(k) is int else _TYPES[k], f"%{i}")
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
            if kind == "float" and self.native(value) == "i32":
                return self.emit(f"bitcast i32 {self.read(value, 'i32')} to float")
            addr = self.slot(value, kind)
            return self.emit(f"load {kind}, ptr {addr}")
        if kind == "double" and re.fullmatch("0[dD][0-9a-fA-F]{16}", value):
            return "0x" + value[2:]
        if kind == "float" and re.fullmatch("0[fF][0-9a-fA-F]{8}", value):
            return f"bitcast (i32 {int(value[2:], 16)} to float)"
        require(
            kind in ("i16", "i32", "i64")
            and re.fullmatch(r"-?(?:0|[1-9]\d{0,19}|0[xX][0-9a-fA-F]{1,16})", value),
            "Unsupported PTX literal",
        )
        n = int(value, 0)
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
        m = re.fullmatch(rf"\[({_REG}|{_IDENT})([+-]\d{{1,9}})?\]", value)
        require(m, "Expected PTX global address")
        require(
            self.private == (m[1] in self.private_regs), "PTX private address mismatch"
        )
        require(
            self.local == (m[1] in self.shared or m[1] in self.shared_regs),
            "PTX address space mismatch",
        )
        base = self.shared[m[1]] if m[1] in self.shared else self.read(m[1], "ptr")
        if m[2]:
            return self.emit(f"getelementptr i8, ptr {base}, i64 {int(m[2])}")
        return base

    def value(self, op, v, dest):
        if op == "mov.u64" and len(v) == 1 and v[0] in self.static:
            return "ptr", self.static[v[0]]
        if op == "mov.u64" and len(v) == 1 and v[0] in self.stack:
            self.private_regs.add(dest)
            return "ptr", self.stack[v[0]][0]
        if op == "mov.u64" and len(v) == 1 and v[0] in self.private_regs:
            self.private_regs.add(dest)
        if op == "mov.u64" and len(v) == 1 and v[0] in self.shared:
            self.shared_regs.add(dest)
            return "ptr", self.shared[v[0]]
        if op.startswith(("ld.global.nc.", "ld.global.cg.")):
            op = op.replace(".nc.", ".").replace(".cg.", ".")
        if op in ("unpack.high.b32", "unpack.low.b32") and len(v) == 1:
            data = (
                self.read(v[0], "i64")
                if self.native(v[0]) == "i64"
                else self.emit(f"bitcast double {self.read(v[0], 'double')} to i64")
            )
            if op == "unpack.high.b32":
                data = self.emit(f"lshr i64 {data}, 32")
            return "i32", self.emit(f"trunc i64 {data} to i32")
        if op == "pack.b64" and len(v) == 2:
            a, b = [self.emit(f"zext i32 {self.read(x, 'i32')} to i64") for x in v]
            b = self.emit(f"shl i64 {b}, 32")
            bits = self.emit(f"or i64 {a}, {b}")
            if self.native(dest) == "i64":
                return "i64", bits
            return "double", self.emit(f"bitcast i64 {bits} to double")
        if op == "rcp.approx.ftz.f64" and len(v) == 1:
            # 1.11.20 reciprocal in the checked, normal binary64 domain.
            data = self.emit(f"bitcast double {self.read(v[0], 'double')} to i64")
            top = self.emit(f"and i64 {data}, -4294967296")
            arg = self.emit(f"bitcast i64 {top} to double")
            inv = self.emit(f"fdiv double 1.0, {arg}")
            data = self.emit(f"bitcast double {inv} to i64")
            top = self.emit(f"and i64 {data}, -4294967296")
            return "double", self.emit(f"bitcast i64 {top} to double")
        if op == "div.rn.f64" and len(v) == 2:
            a, b = [self.read(x, "double") for x in v]
            return "double", self.emit(f"fdiv double {a}, {b}")
        if op == "mul.rn.f32" and len(v) == 2:
            return "float", self.call("llvm.nvvm.mul.rn.f", "float", ["float"] * 2, v)
        if op in ("add.rn.f64", "add.rn.f32", "sub.rn.f32"):
            op = op.replace(".rn.", ".")
        if op in ("setp.eq.b64", "setp.ne.b64", "setp.eq.b32", "setp.ne.b32"):
            op = op.replace(".b", ".u")
        if (
            len(v) == 2
            and re.fullmatch(r"setp\.(eq|ne)\.[su]64", op)
            and v[1] == "0"
            and self.slots.get(v[0], (None,))[0] == "ptr"
        ):
            ptr = self.read(v[0], "ptr")
            return "i1", self.emit(f"icmp {op.split('.')[1]} ptr {ptr}, null")
        if (
            op in ("mov.u64", "mov.b64")
            and len(v) == 1
            and self.slots.get(v[0], (None,))[0] == "ptr"
        ):
            return "ptr", self.read(v[0], "ptr")
        if op in ("selp.u64", "selp.b64") and len(v) == 3 and dest in self.addresses:
            a, b = [self.read(x, "ptr") for x in v[:2]]
            return "ptr", self.emit(
                f"select i1 {self.read(v[2], 'i1')}, ptr {a}, ptr {b}"
            )
        if op == "mov.pred" and len(v) == 1 and v[0].startswith("%"):
            return "i1", self.read(v[0], "i1")
        if op == "mov.pred" and v in (["0"], ["1"]):
            return "i1", v[0]
        if (
            op in ("cvt.s64.s32", "cvt.u64.u32")
            and len(v) == 1
            and v[0].startswith("%")
            and self.native(v[0]) == "i64"
        ):
            word = self.emit(f"trunc i64 {self.read(v[0], 'i64')} to i32")
            cast = "sext" if op == "cvt.s64.s32" else "zext"
            return "i64", self.emit(f"{cast} i32 {word} to i64")
        if op == "ld.global.u64" and dest in self.addresses and len(v) == 1:
            return "ptr", self.emit(f"load ptr, ptr {self.address(v[0])}, align 8")
        if self.words and not self.local and op == "ld.global.u64" and len(v) == 1:
            base = self.address(v[0])
            high = self.emit(f"getelementptr i8, ptr {base}, i64 4")
            lo, hi = [
                self.emit(f"load i32, ptr {addr}, align 4") for addr in (base, high)
            ]
            low = self.emit(f"zext i32 {lo} to i64")
            upper = self.emit(f"zext i32 {hi} to i64")
            bits = self.emit(f"shl i64 {upper}, 32")
            return "i64", self.emit(f"or i64 {low}, {bits}")
        if self.words and not self.local and op == "ld.global.f32" and len(v) == 1:
            word = self.emit(f"load i32, ptr {self.address(v[0])}, align 4")
            return "float", self.emit(f"bitcast i32 {word} to float")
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
        if op in ("ld.global.u8", "ld.global.s8") and len(v) == 1:
            byte = self.emit(f"load i8, ptr {self.address(v[0])}, align 1")
            width = self.native(dest)
            require(width in ("i16", "i32", "i64"))
            ext = "sext" if op.endswith(".s8") else "zext"
            return width, self.emit(f"{ext} i8 {byte} to {width}")
        if op in (
            "ld.param.u64",
            "ld.param.u32",
            "ld.param.s32",
            "ld.param.f32",
            "ld.param.f64",
        ):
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
                "ld.global.f64",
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
                f"load {k}, ptr {self.address(v[0])}, align {8 if k in ('i64', 'double') else 4}"
            )
        if (
            op
            in (
                "mov.u32",
                "mov.u64",
                "mov.s32",
                "mov.f32",
                "mov.b32",
                "mov.b64",
                "mov.u16",
                "mov.f64",
            )
            and len(v) == 1
        ):
            if (
                op == "mov.b32"
                and v[0].startswith("%")
                and self.native(v[0]) == "float"
            ):
                return k, self.emit(f"bitcast float {self.read(v[0], 'float')} to i32")
            if op == "mov.b32" and re.fullmatch(r"0[fF][0-9A-Fa-f]{8}", v[0]):
                return k, str(int(v[0][2:], 16))
            if op == "mov.u32" and v[0] == "WARP_SZ":
                return k, "32"
            axis = re.fullmatch(r"%(ctaid|nctaid|tid|ntid)\.([xyz])", v[0])
            if axis and k == "i32":
                return k, self.call("llvm.nvvm.read.ptx.sreg." + v[0][1:], k, [], [])
            return k, self.read(v[0], k)
        dot = re.fullmatch(r"dp4a\.([su])32\.([su])32", op)
        if dot and len(v) == 3:
            return "i32", self.call(f"mp_dp4a_{dot[1]}{dot[2]}", "i32", ["i32"] * 3, v)
        dot = re.fullmatch(r"dp2a\.(lo|hi)\.([su])32\.([su])32", op)
        if dot and len(v) == 3:
            fn = f"mp_dp2a_{dot[1]}_{dot[2]}{dot[3]}"
            return "i32", self.call(fn, "i32", ["i32"] * 3, v)
        if op in ("sad.s32", "sad.u32") and len(v) == 3:
            a, b, acc = [self.read(x, "i32") for x in v]
            pred = "sge" if op == "sad.s32" else "uge"
            ge = self.emit(f"icmp {pred} i32 {a}, {b}")
            # Plain LLVM sub/add wrap even at opposite signed extrema.
            ab = self.emit(f"sub i32 {a}, {b}")
            ba = self.emit(f"sub i32 {b}, {a}")
            diff = self.emit(f"select i1 {ge}, i32 {ab}, i32 {ba}")
            return "i32", self.emit(f"add i32 {diff}, {acc}")
        shift = re.fullmatch(r"shf\.([lr])\.(wrap|clamp)\.b32", op)
        if shift and len(v) == 3:
            target = f"mp_funnel_{shift[1]}_{shift[2]}"
            return "i32", self.call(target, "i32", ["i32"] * 3, v)
        if op == "prmt.b32" and len(v) == 3:
            return "i32", self.call("mp_prmt", "i32", ["i32"] * 3, v)
        if op in ("mul.wide.s16", "mul.wide.u16") and len(v) == 2:
            cast = "sext" if op.endswith(".s16") else "zext"
            a, b = [self.emit(f"{cast} i16 {self.read(x, 'i16')} to i32") for x in v]
            return "i32", self.emit(f"mul i32 {a}, {b}")
        if op in ("add.s16", "add.u16", "sub.s16", "sub.u16") and len(v) == 2:
            left, right = [self.read(arg, "i16") for arg in v]
            return "i16", self.emit(f"{op[:3]} i16 {left}, {right}")
        if (
            op in ("mul.hi.s16", "mul.hi.u16", "mul.lo.s16", "mul.lo.u16")
            and len(v) == 2
        ):
            _, prod = self.value("mul.wide." + op[-3:], v, dest)
            if ".hi." in op:
                prod = self.emit(f"lshr i32 {prod}, 16")
            return "i16", self.emit(f"trunc i32 {prod} to i16")
        if op in ("mad.wide.s16", "mad.wide.u16") and len(v) == 3:
            _, prod = self.value("mul.wide." + op[-3:], v[:2], dest)
            return "i32", self.emit(f"add i32 {prod}, {self.read(v[2], 'i32')}")
        if op in ("mul.hi.s32", "mul.hi.u32") and len(v) == 2:
            _, product = self.value("mul.wide." + op[-3:], v, dest)
            shifted = self.emit(f"lshr i64 {product}, 32")
            return "i32", self.emit(f"trunc i64 {shifted} to i32")
        if op in ("mul.wide.s32", "mul.wide.u32") and len(v) == 2:
            cast = "sext" if op.endswith(".s32") else "zext"
            a, b = [self.emit(f"{cast} i32 {self.read(x, 'i32')} to i64") for x in v]
            return "i64", self.emit(f"mul i64 {a}, {b}")
        if op in ("add.s64", "add.u64", "sub.s64", "sub.u64") and len(v) == 2:
            kinds = [self.slots.get(x, (None,))[0] for x in v]
            if "ptr" in kinds:
                i = kinds.index("ptr")
                if v[i] in self.private_regs:
                    self.private_regs.add(dest)
                if v[i] in self.shared_regs:
                    self.shared_regs.add(dest)
                a = self.read(v[i], "ptr")
                b = self.read(v[1 - i], "i64")
                if op.startswith("sub."):
                    require(i == 0, "Pointer subtraction needs an integer offset")
                    b = self.emit(f"sub i64 0, {b}")
                if v[i] in self.shared_regs and self.byte_dynamic:
                    return "ptr", self.emit(
                        f"getelementptr [0 x i8], ptr {a}, i64 0, i64 {b}"
                    )
                if dest in self.table_values:
                    idx = self.emit(f"ashr i64 {b}, 2")
                    return "ptr", self.emit(f"getelementptr float, ptr {a}, i64 {idx}")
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
        if re.fullmatch(r"(?:and|or|xor|not)\.(?:b16|b32|b64|pred)", op):
            code = op.split(".")[0]
            require(len(v) == (1 if code == "not" else 2))
            a = self.read(v[0], k)
            if code == "not":
                return k, self.emit(f"xor {k} {a}, -1")
            return k, self.emit(f"{code} {k} {a}, {self.read(v[1], k)}")
        if (
            op
            in (
                "shr.u16",
                "shr.s16",
                "shl.b16",
                "shl.b32",
                "shl.b64",
                "shr.u32",
                "shr.u64",
                "shr.s32",
                "shr.s64",
            )
            and len(v) == 2
        ):
            if v[1].startswith("%") and op in ("shl.b32", "shr.u32"):
                amount = self.read(v[1], "i32")
                valid = self.emit(f"icmp ult i32 {amount}, 32")
                safe = self.emit(f"and i32 {amount}, 31")
                code = "shl" if op == "shl.b32" else "lshr"
                shifted = self.emit(f"{code} i32 {self.read(v[0], k)}, {safe}")
                return k, self.emit(f"select i1 {valid}, i32 {shifted}, i32 0")
            require(
                v[1].isdigit() and len(v[1]) <= 2 and int(v[1]) < int(k[1:]),
                "Unsupported PTX shift",
            )
            code = "shl" if op.startswith("shl") else "ashr" if ".s" in op else "lshr"
            return k, self.emit(f"{code} {k} {self.read(v[0], k)}, {int(v[1])}")
        casts = {
            "cvt.rzi.s32.f64": ("fptosi", "double", "i32"),
            "cvt.rn.f32.s16": ("sitofp", "i16", "float"),
            "cvt.rn.f64.s64": ("sitofp", "i64", "double"),
            "cvt.rn.f64.u16": ("uitofp", "i16", "double"),
            "cvt.s32.s16": ("sext", "i16", "i32"),
            "cvt.u32.u16": ("zext", "i16", "i32"),
            "cvt.rn.f32.u16": ("uitofp", "i16", "float"),
            "cvt.rn.f32.u64": ("uitofp", "i64", "float"),
            "cvt.rn.f32.s64": ("sitofp", "i64", "float"),
            "cvt.rzi.s64.f32": ("fptosi", "float", "i64"),
            "cvt.rzi.u64.f32": ("fptoui", "float", "i64"),
            "cvt.f64.f32": ("fpext", "float", "double"),
            "cvt.rn.f32.f64": ("fptrunc", "double", "float"),
            "cvt.rn.f64.s32": ("sitofp", "i32", "double"),
            "cvt.u16.u32": ("trunc", "i32", "i16"),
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
            # PTX clamps on overflow. A plain LLVM fptosi can be poison.
            return "i32", self.call("llvm.fptosi.sat.i32.f32", "i32", ["float"], v)
        if op in ("bfe.s32", "bfe.u32") and len(v) == 3:
            require(all(s.isdigit() and len(s) <= 2 for s in v[1:]))
            pos, width = map(int, v[1:])
            require(width > 0 and pos + width <= 32)
            a = self.read(v[0], "i32")
            b = self.emit(f"shl i32 {a}, {32 - pos - width}")
            code = "ashr" if op == "bfe.s32" else "lshr"
            return "i32", self.emit(f"{code} i32 {b}, {32 - width}")
        if op in ("mad.wide.u32", "mad.wide.s32") and len(v) == 3:
            cast = "sext" if op.endswith(".s32") else "zext"
            a, b = [
                self.emit(f"{cast} i32 {self.read(x, 'i32')} to i64") for x in v[:2]
            ]
            mul = self.emit(f"mul i64 {a}, {b}")
            if self.slots.get(v[2], (None,))[0] == "ptr":
                return "ptr", self.emit(
                    f"getelementptr i8, ptr {self.read(v[2], 'ptr')}, i64 {mul}"
                )
            return "i64", self.emit(f"add i64 {mul}, {self.read(v[2], 'i64')}")
        if op == "cvt.rni.s32.f32" and len(v) == 1:
            rounded = self.call("llvm.rint.f32", "float", ["float"], v)
            self.intrinsics["llvm.fptosi.sat.i32.f32"] = (
                "declare i32 @llvm.fptosi.sat.i32.f32(float)"
            )
            return "i32", self.emit(
                f"call i32 @llvm.fptosi.sat.i32.f32(float {rounded})"
            )
        if op == "cvt.rzi.u32.f32" and len(v) == 1:
            return "i32", self.call("llvm.fptoui.sat.i32.f32", "i32", ["float"], v)
        if op in ("cvt.s8.s32", "cvt.u8.u32") and len(v) == 1:
            byte = self.emit(f"trunc i32 {self.read(v[0], 'i32')} to i8")
            extend = "sext" if op == "cvt.s8.s32" else "zext"
            return "i16", self.emit(f"{extend} i8 {byte} to i16")
        if op in ("cvt.s32.s8", "cvt.s8.s32") and len(v) == 1:
            byte = self.emit(f"trunc i32 {self.read(v[0], 'i32')} to i8")
            target = "i32" if op == "cvt.s32.s8" else "i16"
            return target, self.emit(f"sext i8 {byte} to {target}")
        if op == "cvt.s16.s8" and len(v) == 1:
            byte = self.emit(f"trunc i16 {self.read(v[0], 'i16')} to i8")
            return "i16", self.emit(f"sext i8 {byte} to i16")
        if (
            op in ("clz.b32", "clz.b64", "popc.b32", "popc.b64", "brev.b32", "brev.b64")
            and len(v) == 1
        ):
            kind = "i" + op[-2:]
            cmd = op.split(".")[0]
            intrinsic = {"clz": "ctlz", "popc": "ctpop", "brev": "bitreverse"}[cmd]
            fn = f"llvm.{intrinsic}.{kind}"
            if cmd == "clz":
                self.intrinsics[fn] = f"declare {kind} @{fn}({kind},i1)"
                bits = self.read(v[0], kind)
                result = self.emit(f"call {kind} @{fn}({kind} {bits}, i1 false)")
            else:
                result = self.call(fn, kind, [kind], v)
            if cmd != "brev" and kind == "i64":
                return "i32", self.emit(f"trunc i64 {result} to i32")
            return kind, result
        rounding = {
            "cvt.rmi.f32.f32": "floor",
            "cvt.rpi.f32.f32": "ceil",
            "cvt.rni.f32.f32": "rint",
        }
        if op in rounding and len(v) == 1:
            return k, self.call("llvm." + rounding[op] + ".f32", k, [k], v)
        if op in _APPROX and len(v) == 1:
            return k, self.call(_APPROX[op], k, [k], v)
        if op == "mul.rp.f64" and len(v) == 2:
            return k, self.call("mp_mul_up_double", k, [k, k], v)
        if op in ("add.f64", "sub.f64", "mul.f64") and len(v) == 2:
            a, b = [self.read(x, k) for x in v]
            return k, self.emit(f"f{op[:3]} double {a}, {b}")
        if op == "add.rz.f32" and len(v) == 2:
            return k, self.call("llvm.nvvm.add.rz.f", k, [k, k], v)
        if op in ("min.f64", "max.f64") and len(v) == 2:
            return k, self.call("llvm." + op[:3] + "num.f64", k, [k, k], v)
        if op in ("bfi.b64", "bfi.b32") and len(v) == 4:
            require(all(x.isdigit() and len(x) <= 2 for x in v[2:]))
            pos, width = map(int, v[2:])
            bits = int(k[1:])
            require(pos < bits and 0 < width <= bits - pos)
            mask = ((1 << width) - 1) << pos
            lo = self.emit(f"and {k} {self.read(v[1], k)}, {~mask & ((1 << bits) - 1)}")
            hi = self.emit(f"shl {k} {self.read(v[0], k)}, {pos}")
            hi = self.emit(f"and {k} {hi}, {mask}")
            return k, self.emit(f"or {k} {lo}, {hi}")
        if op == "neg.f64" and len(v) == 1:
            return k, self.emit(f"fneg double {self.read(v[0], k)}")
        if op == "fma.rn.f64" and len(v) == 3:
            return k, self.call("llvm.fma.f64", k, [k] * 3, v)
        if op == "rcp.rn.f64" and len(v) == 1:
            return k, self.emit(f"fdiv double 1.0, {self.read(v[0], k)}")
        if op == "abs.s32" and len(v) == 1:
            x = self.read(v[0], k)
            test = self.emit(f"icmp slt i32 {x}, 0")
            neg = self.emit(f"sub i32 0, {x}")
            return k, self.emit(f"select i1 {test}, i32 {neg}, i32 {x}")
        if op == "cvt.rzi.f32.f32" and len(v) == 1:
            return k, self.call("llvm.trunc.f32", k, [k], v)
        if op in ("fma.rm.f32", "fma.rp.f32", "fma.rz.f32") and len(v) == 3:
            mode = op.split(".")[1]
            return k, self.call(f"llvm.nvvm.fma.{mode}.f", k, [k, k, k], v)
        if op in ("rcp.rn.f32", "rcp.approx.f32") and len(v) == 1:
            return k, self.emit(f"fdiv float 1.0, {self.read(v[0], k)}")
        if op == "cvt.sat.f32.f32" and len(v) == 1:
            lo = self.call("llvm.maxnum.f32", k, [k, k], [v[0], "0f00000000"])
            self.intrinsics["llvm.minnum.f32"] = (
                "declare float @llvm.minnum.f32(float, float)"
            )
            return k, self.emit(f"call float @llvm.minnum.f32(float {lo}, float 1.0)")
        if op in ("min.f32", "max.f32") and len(v) == 2:
            return k, self.call("llvm." + op[:3] + "num.f32", k, [k, k], v)
        if (
            op in ("add.f32", "sub.f32", "mul.f32", "div.rn.f32", "div.full.f32")
            and len(v) == 2
        ):
            code = "f" + op.split(".")[0]
            a, b = [self.read(x, k) for x in v]
            return k, self.emit(f"{code} {k} {a}, {b}")
        if op in ("neg.s32", "neg.s64") and len(v) == 1:
            return k, self.emit(f"sub {k} 0, {self.read(v[0], k)}")
        m = re.fullmatch(r"(min|max)\.([su])(32|64)", op)
        if m and len(v) == 2:
            return k, self.call(f"llvm.{m[2]}{m[1]}.{k}", k, [k, k], v)
        if op in ("setp.num.f32", "setp.nan.f32") and len(v) == 2:
            # Use the IEEE exponent and fraction directly, including with
            # Metal fast math. Infinity is ordered, either NaN is unordered.
            flags = []
            for arg in v:
                raw = self.emit(f"bitcast float {self.read(arg, k)} to i32")
                mag = self.emit(f"and i32 {raw}, 2147483647")
                flags.append(self.emit(f"icmp ugt i32 {mag}, 2139095040"))
            unordered = self.emit(f"or i1 {flags[0]}, {flags[1]}")
            return "i1", unordered if op == "setp.nan.f32" else self.emit(
                f"xor i1 {unordered}, true"
            )
        if op == "neg.f32" and len(v) == 1:
            return k, self.emit(f"fneg float {self.read(v[0], k)}")
        if op in ("fma.rn.f32", "abs.f32", "sqrt.rn.f32") and len(v) == (
            3 if op.startswith("fma") else 1
        ):
            fn = {"fma.rn.f32": "fma", "abs.f32": "fabs", "sqrt.rn.f32": "sqrt"}[op]
            return k, self.call("llvm." + fn + ".f32", k, [k] * len(v), v)
        m = re.fullmatch(
            r"setp\.((?:eq|ne|lt|le|gt|ge)u?)\.([su]16|[su]32|[su]64|f32|f64)", op
        )
        if m and len(v) == 2:
            pred = m[1]
            if k in ("float", "double"):
                code = "fcmp " + ("u" if pred.endswith("u") else "o") + pred[:2]
            elif pred.endswith("u"):
                raise Unsupported("Invalid PTX comparison")
            else:
                code = "icmp " + ("" if pred in ("eq", "ne") else m[2][0]) + pred
            a, b = [self.read(x, k) for x in v]
            return "i1", self.emit(f"{code} {k} {a}, {b}")
        if re.fullmatch(r"selp\.(?:f32|f64|b16|[sub]32|[sub]64)", op) and len(v) == 3:
            a, b = [self.read(x, k) for x in v[:2]]
            return k, self.emit(f"select i1 {self.read(v[2], 'i1')}, {k} {a}, {k} {b}")
        if op == "atom.global.cas.b32" and len(v) == 3:
            addr = self.address(v[0])
            expected, desired = (self.read(x, "i32") for x in v[1:])
            pair = self.emit(
                f"cmpxchg ptr {addr}, i32 {expected}, i32 {desired} monotonic monotonic"
            )
            return "i32", self.emit(f"extractvalue {{ i32, i1 }} {pair}, 0")
        if op in ("atom.global.inc.u32", "atom.global.dec.u32") and len(v) == 2:
            name = "mp_atomic_" + op.split(".")[2]
            self.intrinsics[name] = f"declare i32 @{name}(ptr, i32)"
            addr = self.address(v[0])
            return "i32", self.emit(
                f"call i32 @{name}(ptr {addr}, i32 {self.read(v[1], 'i32')})"
            )
        if op in ATOMIC_WIDE and len(v) == 2:
            return "i64", self.emit(
                f"atomicrmw {ATOMIC_WIDE[op]} ptr {self.address(v[0])}, i64 {self.read(v[1], 'i64')} monotonic"
            )
        if op in ATOMIC_WORDS and len(v) == 2:
            code = ATOMIC_WORDS[op]
            return k, self.emit(
                f"atomicrmw {code} ptr {self.address(v[0])}, i32 {self.read(v[1], k)} monotonic"
            )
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

        self.checks = {}
        self.flags = {}
        assignments = {}
        for j, (op, v, _) in enumerate(self.ops):
            if v and v[0].startswith("%") and not op.startswith(("st.", "red.", "bra")):
                assignments.setdefault(v[0], []).append(j)
        pending = [0]
        while pending:
            i = pending.pop()
            defined = incoming[i]
            op, v, pred = self.ops[i]
            if op == "bar.sync":
                require(v == ["0"], "Unsupported barrier")
            if op == "ret":
                require(not v)
                continue
            require(not v if op == "trap" else v, "Invalid PTX operands")
            if op in ("bra", "bra.uni"):
                require(len(v) == 1 and v[0] in self.labels, "Unknown PTX label")
                edges = [self.labels[v[0]]]
                uses = []
                if pred:
                    edges.append(i + 1)
                    uses = [pred.lstrip("!")]
            else:
                edges = [i + 1]
                uses = v if op.startswith(("st.", "red.")) else v[1:]
            for operand in uses:
                for r in re.findall(_REG, operand):
                    if defined & bit(r):
                        continue
                    # A later branch may exclude the edge which bypassed a
                    # definition. Reject direct skips and never synthesize a
                    # pointer. For scalar joins carry validity through PHIs
                    # and fail at runtime if a lane actually takes that edge.
                    writes = assignments.get(r, [])
                    require(
                        writes
                        and writes[0] < i
                        and self.native(r) in ("float", "i32")
                        and any(pred for _, _, pred in self.ops[writes[0] + 1 : i]),
                        "Uninitialized PTX register",
                    )
                    self.checks.setdefault(i, set()).add(r)
                    self.flags.setdefault(r, f"%valid{len(self.flags)}")
                    require(len(self.flags) <= 32)
            if op not in ("bra", "bra.uni", "bar.sync", "trap") and not op.startswith(
                ("st.", "red.")
            ):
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
        require(len(starts) <= (1400 if self.lifted else 220), "Too many PTX blocks")
        terminated = True
        for i, (op, v, pred) in enumerate(self.ops):
            if i in starts:
                if not terminated:
                    self.lines.append(f"br label %bb{i}")
                self.lines.append(f"bb{i}:")
            for reg in sorted(self.checks.get(i, ())):
                self.intrinsics["mp_assert"] = "declare void @mp_assert(i32)"
                valid = self.emit(f"load i32, ptr {self.flags[reg]}")
                self.lines.append(f"call void @mp_assert(i32 {valid})")
            self.private = op in ("ld.local.u32", "st.local.u32")
            if self.private:
                op = op.replace(".local.", ".global.")
            self.local = ".shared." in op
            if self.local:
                require(
                    op
                    in (
                        "ld.shared.u8",
                        "st.shared.u8",
                        "ld.shared.u32",
                        "st.shared.u32",
                        "ld.shared.f32",
                        "st.shared.f32",
                        "atom.shared.inc.u32",
                        "atom.shared.dec.u32",
                        *(
                            name.replace(".global.", ".shared.")
                            for name in ATOMIC_WORDS
                        ),
                        "atom.shared.cas.b32",
                        "atom.shared.add.f32",
                    )
                )
                op = op.replace(".shared.", ".global.")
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
            elif op == "trap":
                self.intrinsics["mp_assert"] = "declare void @mp_assert(i32)"
                self.lines.append("call void @mp_assert(i32 0)")
            elif op == "bar.sync":
                self.intrinsics["llvm.nvvm.barrier0"] = (
                    "declare void @llvm.nvvm.barrier0()"
                )
                self.lines.append("call void @llvm.nvvm.barrier0()")
            elif op.startswith("red."):
                # No destination register. Preserve address and data operands
                # in the same initialization checks used for stores.
                atom = "atom." + op[4:]
                require(
                    len(v) == 2
                    and (ATOMIC_WIDE.get(atom) or ATOMIC_WORDS.get(atom))
                    in ("add", "and", "or", "xor", "min", "max", "umin", "umax"),
                    "Expected a supported global reduction",
                )
                self.value(atom, v, None)
            elif op == "st.global.u64" and len(v) == 2 and v[1] in self.table_values:
                ptr = self.read(v[1], "ptr")
                self.lines.append(f"store ptr {ptr}, ptr {self.address(v[0])}, align 8")
            elif op == "st.global.u8":
                require(len(v) == 2)
                width = self.native(v[1]) if v[1].startswith("%") else "i16"
                require(width in ("i16", "i32", "i64"))
                byte = self.emit(f"trunc {width} {self.read(v[1], width)} to i8")
                self.lines.append(f"store i8 {byte}, ptr {self.address(v[0])}, align 1")
            elif op in (
                "st.global.f32",
                "st.global.u32",
                "st.global.s32",
                "st.global.u64",
                "st.global.s64",
                "st.global.f64",
            ):
                require(len(v) == 2)
                k = _TYPES[op.split(".")[-1]]
                if k == "i32" and v[1].startswith("%") and self.native(v[1]) == "i64":
                    val = self.emit(f"trunc i64 {self.read(v[1], 'i64')} to i32")
                else:
                    val = self.read(v[1], k)
                if self.words and k == "float" and not self.local:
                    val = self.emit(f"bitcast float {val} to i32")
                    k = "i32"
                addr = self.address(v[0])
                if self.words and not self.local and op == "st.global.u64":
                    hi = self.emit(f"lshr i64 {val}, 32")
                    upper = self.emit(f"getelementptr i8, ptr {addr}, i64 4")
                    for data, ptr in ((val, addr), (hi, upper)):
                        word = self.emit(f"trunc i64 {data} to i32")
                        self.lines.append(f"store i32 {word}, ptr {ptr}, align 4")
                    continue
                self.lines.append(
                    f"store {k} {val}, ptr {addr}, align {8 if k in ('i64', 'double') else 4}"
                )
            else:
                start = len(self.lines)
                kind, val = self.value(op, v[1:], v[0])
                if op.startswith("ld.global.nc."):
                    self.nc.update(
                        line.split(" = ")[0]
                        for line in self.lines[start:]
                        if " = load " in line and ", align " in line
                    )
                if kind == "float" and self.native(v[0]) == "i32":
                    val = self.emit(f"bitcast float {val} to i32")
                    kind = "i32"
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
                if v[0] in self.flags:
                    self.lines.append(f"store i32 1, ptr {self.flags[v[0]]}")
        params = ", ".join(k + " " + name for k, name in self.args.values())
        return "\n".join(
            [
                *self.globals,
                *self.intrinsics.values(),
                f"define ptx_kernel void @entry({params}) local_unnamed_addr {{",
                *(
                    f"{addr} = alloca [{n} x i32], align 4"
                    for addr, n in self.stack.values()
                ),
                *(f"{s} = alloca {k}" for k, s in self.slots.values()),
                *(f"{flag} = alloca i32" for flag in self.flags.values()),
                *(f"store i32 0, ptr {flag}" for flag in self.flags.values()),
                *(
                    f"store {self.slots[r][0]} zeroinitializer, ptr {self.slots[r][1]}"
                    for r in self.flags
                ),
                "br label %bb0",
                *self.lines,
                "}",
            ]
        )


def compile_module(text):
    require(type(text) is str and len(text) <= _LIMIT, "Expected PTX text")
    return _compile(text)


@lru_cache(maxsize=32)
def _compile(text, lifted=False):
    from .ptx_nvvm import normalize, required
    from dataclasses import replace

    block = ()
    if (
        type(text) is str
        and len(text) <= (5 * _LIMIT if lifted else _LIMIT)
        and ".reqntid" in text
    ):
        plain = re.sub(r"//[^\n]*", "", text)
        block = required(plain)
        if block:
            text = normalize(plain)
    # Only validated machine images can use the expanded inlining budget.
    # Keep their cache entries separate from user-provided PTX.
    name, *args = parse(text, lifted=lifted)
    try:
        kernel = _lower(args, False, lifted)
    except Unsupported as exc:
        if str(exc) != "Mixed access or conflicting element types":
            raise
        # NVRTC can copy the same FP32 payload via an integer or float
        # register. Reverify all accesses with a common raw 32-bit ABI.
        kernel = _lower(args, True, lifted)
    sizes = {j: size for j, size in enumerate(args[0].values()) if type(size) is int}
    if block:
        require(
            kernel.dynamic_ir is None and kernel.nullable_ir is None,
            "Specialized PTX geometry",
        )
        kernel = replace(kernel, required_block=block)
    return name, kernel, tuple(sizes.items())


ATOMIC_WIDE = {
    "atom.global.add.u64": "add",
    "atom.global.min.u64": "umin",
    "atom.global.max.u64": "umax",
    "atom.global.exch.b64": "xchg",
    "atom.global.and.b64": "and",
    "atom.global.or.b64": "or",
    "atom.global.xor.b64": "xor",
}


ATOMIC_WORDS = {
    "atom.global.exch.b32": "xchg",
    "atom.global.add.s32": "add",
    "atom.global.add.u32": "add",
    "atom.global.and.b32": "and",
    "atom.global.or.b32": "or",
    "atom.global.xor.b32": "xor",
    "atom.global.min.s32": "min",
    "atom.global.min.u32": "umin",
    "atom.global.max.s32": "max",
    "atom.global.max.u32": "umax",
}


def _check_nc(fn, names):
    """Prove every noncoherent load originates from read-only arguments."""
    ops = [op for b in fn.blocks for op in b.instructions]
    roots = set(fn.arguments)
    parents = {}
    for op in ops:
        if op.opcode == "alloca":
            roots.add(op)
        if op.opcode == "getelementptr":
            parents[op] = [next(iter(op.operands))]
        elif op.opcode == "select":
            parents[op] = list(op.operands)[1:]
        elif op.opcode == "phi":
            parents[op] = list(op.operands)

    def origins(ptr):
        seen = set()
        work = [ptr]
        while work:
            p = work.pop()
            if p not in seen:
                seen.add(p)
                if p.value_kind.name == "global_variable":
                    roots.add(p)
                require(
                    p in roots or p in parents, "Unknown pointer in noncoherent module"
                )
                work.extend(parents.get(p, ()))
        require(seen & roots)
        return seen & roots

    writes = set()
    reads = {}
    for op in ops:
        if op.opcode == "call":
            args = list(op.operands)
            if args[-1].name in ("mp_atomic_inc", "mp_atomic_dec"):
                writes.update(origins(args[0]))
        if op.opcode in ("store", "atomicrmw", "cmpxchg"):
            writes.update(origins(list(op.operands)[int(op.opcode == "store")]))
        if op.opcode == "load" and "%" + op.name in names:
            reads["%" + op.name] = origins(next(iter(op.operands)))
    require(
        names == reads.keys() and all(writes.isdisjoint(src) for src in reads.values()),
        "Noncoherent read from writable or unknown storage",
    )


def _lower(args, words, lifted=False):
    try:
        from llvmlite import binding as llvm
    except ImportError as exc:
        raise Unsupported("Install metalport[compiler] to load PTX") from exc

    translator = Translator(*args, words=words)
    translator.lifted = lifted
    ir = translator.llvm()
    try:
        with llvm.create_context() as ctx, llvm.parse_assembly(ir, context=ctx) as mod:
            mod.verify()
            with (
                llvm.create_pipeline_tuning_options(speed_level=1) as tuning,
                llvm.create_pass_builder(None, tuning) as builder,
                llvm.create_new_module_pass_manager() as pm,
            ):
                pm.add_sroa_pass()
                pm.add_post_order_function_attributes_pass()
                pm.run(mod, builder)
            mod.verify()
            if translator.nc:
                _check_nc(mod.get_function("entry"), translator.nc)
            ssa = str(mod)
    except Unsupported:
        raise
    except RuntimeError as exc:
        raise Unsupported("Could not verify PTX control flow") from exc
    require(
        not re.search(
            r"\b(?:undef|poison|alloca(?! \[\d+ x i32\]))\b",
            ssa[ssa.index("define ") :],
        ),
        "Unresolved PTX register",
    )
    return from_llvm(ssa, "entry", _lifted=lifted)
