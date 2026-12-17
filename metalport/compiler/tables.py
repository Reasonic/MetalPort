"""Bounded one-level device pointer tables backed by explicitly supplied buffers.

The shader receives an arena per table and checked (offset, bytes, dtype)
triples. Integer addresses are never dereferenced, even for inttoptr IR.
"""

from .ir import _type, require


def discover(ops):
    """Track direct pointer loads and unmodified i64 loads used by inttoptr."""
    loads = {i for i in ops if i.opcode == "load"}
    casts = {i: next(iter(i.operands)) for i in ops if i.opcode == "inttoptr"}
    for v in set(casts.values()):
        require(
            v in loads
            and _type(v) == "i64"
            and all(
                op in casts or op.opcode == "trunc" for op in ops if v in op.operands
            ),
            "Expected an unmodified table index",
        )
    originals = {op: op for op in loads}
    return {i for i in loads if _type(i) == "ptr"} | set(
        originals[v] for v in casts.values()
    ), {i: originals[v] for i, v in casts.items()}


def configure(gen, deps):
    """Only plain loads/stores with a single, proven table entry are safe."""
    refs = gen.table_loads
    gen.tables = set()
    gen.entries = {}
    gen.segments = set()
    if not refs:
        return
    require(not gen.warps and not gen.load_choices)
    for op in refs:
        slot = gen.ptr[next(iter(op.operands))]
        require(0 <= slot < len(gen.args), "Expected a table parameter")
        gen.tables.add(slot)
        gen.entries[op] = op
        gen.declarations.append(f"uint entry_{gen.env[op]}=0;")
    gen.entries.update(gen.casts)
    for _ in range(len(deps)):
        size = len(gen.entries)
        for op, parents in deps.items():
            if op.opcode == "getelementptr" and parents[0] in gen.entries:
                gen.entries[op] = gen.entries[parents[0]]
        if size == len(gen.entries):
            break
    kinds = {}
    load_slots = set()
    store_slots = set()
    for op in gen.ops:
        args = list(op.operands)
        if op in refs:
            require(args[0] not in gen.entries, "Nested pointer table")
            continue
        if op.opcode in ("load", "store"):
            ptr = args[-1]
            slot = gen.ptr[ptr]
            if slot in gen.tables and ptr not in gen.entries:
                require(
                    op.opcode == "load" and _type(op) == "i64", "Ambiguous table access"
                )
                continue
            if 0 <= slot < len(gen.args):
                (load_slots if op.opcode == "load" else store_slots).add(slot)
                kinds.setdefault(slot, set()).add(
                    _type(op if op.opcode == "load" else args[0])
                )
        if any(arg in gen.entries for arg in args):
            require(
                op.opcode in ("getelementptr", "load", "store", "inttoptr", "trunc"),
                "Escaped table entry",
            )
    gen.table_mixed = load_slots & store_slots
    gen.segments = gen.tables | {s for s, k in kinds.items() if k == {"float", "half"}}


def lookup(gen, op, ptr):
    slot = gen.ptr[ptr]
    off = gen.value(ptr)
    name = gen.env[op]
    tag = f"meta{slot}[index+2]"
    raw = f"ulong(meta{slot}[index])|(ulong(meta{slot}[index+1])<<32)"
    ptr_load = op in gen.entries
    gen.code.extend(
        [
            "{",
            f"ulong entry=ulong({off})/8ul;",
            f"if(ulong({off})%8ul || entry>=ulong(meta{slot}[0]))"
            + "{fail(1u);return;}",
            "uint index=1u+3u*uint(entry);",
        ]
    )
    if ptr_load:
        gen.code.append(f"entry_{name}=index;")
    else:
        gen.code.append(f"if({tag})" + "{fail(1u);return;}")
    if _type(op) == "ptr":
        gen.code.append(f"{name}=0L;")
    else:
        gen.code.append(f"{name}={tag} ? 0ul : ({raw});")
    gen.code.append("}")


def access(gen, i, ptr, data):
    slot = gen.ptr[ptr]
    dtype = _type(data if data is not None else i)
    if slot in gen.tables and ptr not in gen.entries:
        require(data is None and dtype == "i64")
        return lookup(gen, i, ptr)
    require(dtype in ("float", "half", "i32", "double", "i8", "i64"))
    spec = (
        "inout" if slot in gen.table_mixed else "read" if data is None else "write",
        "i8",
    )
    require(
        gen.access.setdefault(slot, spec) == spec,
        "Table entries must be read-only or write-only",
    )
    tag = {"float": 1, "half": 2, "i32": 3, "double": 4, "i64": 4, "i8": 5}[dtype]
    width = (
        1
        if dtype == "i8"
        else 2
        if dtype == "half"
        else 8
        if dtype in ("double", "i64")
        else 4
    )
    word = {1: "uchar", 2: "ushort", 4: "uint", 8: "ulong"}[width]
    integer = "ulong" if width == 8 else "uint"
    entry = f"entry_{gen.env[gen.entries[ptr]]}" if slot in gen.tables else "1u"
    out = gen.code.append
    out("{")
    out(f"uint j={entry}; ulong off=ulong({gen.value(ptr)});")
    out(
        f"if(!j || meta{slot}[j+2]!={tag}u || off%{width}ul || off>=ulong(meta{slot}[j+1]) || off+{width}ul>ulong(meta{slot}[j+1]))"
        + "{fail(1u);return;}"
    )
    out(f"uint base=meta{slot}[j]+uint(off);")
    out(f"if(base+{width}u>uint(n{slot}))" + "{fail(1u);return;}")
    if spec[0] != "read":
        out(
            "uint owner=1u+lane.x+size.x*(lane.y+size.y*(lane.z+size.z*(group_id.x+groups.x*(group_id.y+groups.y*group_id.z))));"
        )
        out(
            f"uint old=atomic_fetch_max_explicit(&seen{slot}[base],owner,memory_order_relaxed);"
        )
        out("if(old && old!=owner){fail(2u);return;}")
    if data is None:
        value = "|".join(
            f"({integer}(b{slot}[base+{a}])<<{8 * a})" for a in range(width)
        )
        out(f"{gen.env[i]}=as_type<{gen.types[dtype]}>({word}({value}));")
    else:
        out(f"{integer} bits={integer}(as_type<{word}>({gen.value(data)}));")
        for a in range(width):
            out(f"b{slot}[base+{a}]=uchar(bits>>{8 * a});")
    out("}")


def pack(kernel, args):
    import torch

    from ..runtime import check_inference

    tags = {
        torch.float32: 1,
        torch.float16: 2,
        torch.int32: 3,
        torch.int64: 4,
        torch.uint8: 5,
    }
    flat = list(args)
    metadata = []
    scatter = []
    owners = {}
    for j, ((role, kind), v) in enumerate(zip(kernel.parameters, args, strict=True)):
        if j in kernel.tables:
            require(
                type(v) is tuple and 0 < len(v) <= 4096,
                "Pass a tuple of resident buffers, never raw addresses",
            )
            parts = v
        elif type(v) is torch.Tensor:
            parts = (v,)
        else:
            require(j not in kernel.segments)
            continue
        for x in parts:
            if type(x) is int and j in kernel.tables:
                require(
                    role == "read" and -(1 << 63) <= x < 1 << 64,
                    "Invalid table metadata",
                )
                continue
            require(
                type(x) is torch.Tensor
                and x.is_mps
                and not x.is_nested
                and x.layout == torch.strided
            )
            key = x.untyped_storage().data_ptr()
            require(
                key not in owners or owners[key] == role == "read",
                "Overlapping table arguments",
            )
            owners[key] = role
        if j not in kernel.segments:
            continue
        desc = [len(parts)]
        buffers = []
        pos = 0
        for x in parts:
            if type(x) is int:
                desc.extend(
                    [((x >> shift) + 2**31) % 2**32 - 2**31 for shift in (0, 32)] + [0]
                )
                continue
            require(
                x.dtype in tags
                and x.is_contiguous()
                and not x.requires_grad
                and not x.is_neg()
                and x.numel() > 0
                and (
                    role == "read"
                    or not x.is_inference()
                    or torch.is_inference_mode_enabled()
                )
            )
            check_inference("pointer table", x)
            size = x.numel() * x.element_size()
            desc.extend([pos, size, tags[x.dtype]])
            pos += size
            require(pos <= 2**24, "Table exceeds 16 MiB")
            buffers.append(x.reshape(-1).view(torch.uint8))
        flat[j] = (
            torch.cat(buffers)
            if buffers
            else torch.zeros(1, device="mps", dtype=torch.uint8)
        )
        metadata.append(torch.tensor(desc, device="mps", dtype=torch.int32))
        if role != "read":
            scatter.extend(
                zip(buffers, flat[j].split([b.numel() for b in buffers]), strict=True)
            )
    return flat, metadata, scatter
