"""Conservative proofs for alternate global addresses and exclusive branches."""


def write_path(gen, choice, bases):
    """A two-buffer join may only feed scalar stores through plain GEPs."""
    if len(bases) != 2 or not all(
        0 <= s < len(gen.args) and b"writeonly" in gen.args[s].attributes for s in bases
    ):
        return None
    reached = {choice}
    todo = [choice]
    stores = False
    while todo:
        current = todo.pop()
        for user in gen.ops:
            args = list(user.operands)
            if current not in args:
                continue
            if user.opcode == "store" and args[1] == current and args[0] != current:
                stores = True
            elif (
                user.opcode == "getelementptr"
                and args[0] == current
                and user not in reached
            ):
                todo.append(user)
                reached.add(user)
            else:
                return None
    return reached if stores else None


def update_path(gen, choice, bases):
    """A merged GEP can carry its base through a paired load and store."""
    if choice.opcode != "phi" or not all(0 <= s < len(gen.args) for s in bases):
        return None
    users = [op for op in gen.ops if choice in op.operands]
    if len(users) != 1 or users[0].opcode != "getelementptr":
        return None
    ptr = users[0]
    uses = [op for op in gen.ops if ptr in op.operands]
    if len(uses) != 2 or {op.opcode for op in uses} != {"load", "store"}:
        return None
    if any(list(op.operands)[-1] != ptr for op in uses):
        return None
    return {choice, ptr}


def separate_atomic_reads(gen, slot):
    """Prove opposing mode branches on a uniform scalar kernel parameter.

    Disable an edge globally, then compute all still reachable blocks.
    Only remove a barrier requirement if no path permits both access
    classes under either outcome. The compare cannot depend on a lane.
    """
    plain = {
        op.block
        for op in gen.ops
        if op.opcode == "load" and gen.ptr.get(next(iter(op.operands))) == slot
    }
    writes = {
        op.block
        for op in gen.ops
        if op.opcode in ("atomicrmw", "cmpxchg")
        and gen.ptr.get(next(iter(op.operands))) == slot
    }
    if not plain or not writes or plain & writes or gen.warps or gen.load_choices:
        return False
    graph = {}
    possible = []
    compares = {
        op
        for op in gen.ops
        if op.opcode == "icmp"
        and all(
            x.value_kind.name == "constant_int"
            or x in gen.args
            and not x.type.is_pointer
            for x in op.operands
        )
    }
    for block in gen.blocks:
        term = list(block.instructions)[-1]
        if term.opcode not in ("ret", "br", "unreachable"):
            return False
        edges = list(term.operands) if term.opcode == "br" else []
        if len(edges) == 3:
            test = edges.pop(0)
            if test in compares or test in gen.args:
                possible.append(block)
        graph[block] = edges
    for branch in possible:
        for side in (0, 1):
            seen = set()
            work = [gen.blocks[0]]
            while work:
                block = work.pop()
                if block in seen:
                    continue
                seen.add(block)
                work.extend(graph[block] if block != branch else [graph[block][side]])
            if seen & plain and seen & writes:
                break
        else:
            return True
    return False


def guarded_input(gen, phi, store):
    """Resolve a phi only on the edge that reaches a conditional store.

    A scheduler can split a predicated clamp and store around unrelated
    arithmetic. Both guards must branch on the same SSA bit, and the
    stored value must come from the same arm of a simple diamond.
    """
    join, dest = phi.block, store.block
    incoming = dict(zip(phi.incoming_blocks, phi.operands))
    if len(incoming) != 2 or len({join, dest, *incoming}) != 4:
        return None
    branches = {}
    parents = {}
    for op in gen.ops:
        if op.opcode in ("switch", "indirectbr", "callbr", "invoke"):
            return None
        if op.opcode == "br":
            operands = tuple(op.operands)
            branches[op.block] = operands
            for target in operands[-2:]:
                if target.value_kind.name == "basic_block":
                    parents.setdefault(target, []).append(op.block)
    guard = branches.get(join, ())
    if len(guard) != 3 or parents.get(dest) != [join]:
        return None
    for arm, value in incoming.items():
        if branches.get(arm) != (join,):
            continue
        root = next(k for k in incoming if k != arm)
        first = branches.get(root, ())
        if (
            len(first) == 3
            and first[0] == guard[0]
            and set(first[1:]) == {arm, join}
            and parents.get(arm) == [root]
            and first.index(arm) == guard.index(dest)
        ):
            return value
    return None


def clamp_stores(gen, slots):
    """Find sole integer clamps whose load is the exact destination.

    For unchanged initialized data the dominating load has already
    checked bounds and recorded the reader. Elide only the redundant
    write. Never remove ownership checks on updates or fresh outputs.
    """
    if not slots or gen.segments or gen.store_choices or gen.load_choices:
        return {}
    ops = {op: op for op in gen.ops}
    accesses = {s: [] for s in slots if 0 <= s < len(gen.args)}
    for op in gen.ops:
        args = list(op.operands)
        if op.opcode in ("load", "store", "atomicrmw", "cmpxchg"):
            slot = gen.ptr.get(args[1 if op.opcode == "store" else 0])
            if slot in accesses:
                accesses[slot].append(op)
        elif op.opcode == "call" and any(gen.ptr.get(v) in accesses for v in args):
            return {}
    found = {}
    for slot, items in accesses.items():
        if len(items) != 2 or {op.opcode for op in items} != {"store", "load"}:
            continue
        load, store = sorted(items, key=lambda op: op.opcode)
        val, addr = store.operands
        if str(load.type) != "i32" or next(iter(load.operands)) != addr:
            continue
        expr = ops.get(val)
        if expr is not None and expr.opcode == "phi":
            expr = ops.get(guarded_input(gen, expr, store))
        if expr is None:
            continue
        a = list(expr.operands)
        if (
            expr.opcode == "call"
            and len(a) == 3
            and a[-1].name
            in (
                "llvm.umin.i32",
                "llvm.umax.i32",
                "llvm.smin.i32",
                "llvm.smax.i32",
            )
        ):
            values = a[:2]
        elif expr.opcode == "select":
            # Older targets use ISETP followed by SEL. Only an ordered
            # integer comparison selecting exactly its own operands is a
            # min/max. A distinct predicate or a changed input is unsafe.
            compare = ops.get(a[0])
            if (
                compare is None
                or compare.opcode != "icmp"
                or not any(
                    f"icmp {kind} i32 " in str(compare)
                    for kind in ("ugt", "uge", "ult", "ule", "sgt", "sge", "slt", "sle")
                )
            ):
                continue
            values = a[1:]
            if set(compare.operands) != set(values):
                continue
        else:
            continue
        if load in values and all(
            x == load or x in gen.args or x.value_kind.name == "constant_int"
            for x in values
        ):
            found[store] = (slot, load)
    return found


def selected_cast(gen, cast):
    """Return the dominating predicate for a speculative FP-to-int conversion.

    LLVM select masks poison on the unselected side. Follow only single-use,
    same-block chains of pure, non-trapping integer operations. The predicate
    must already be available when emitting the conversion. Reject any other
    use, including a branch, pointer, PHI or second consumer.
    """
    if gen.warps:
        return
    if not hasattr(gen, "_cast_users"):
        from collections import defaultdict

        users = defaultdict(list)
        for op in gen.ops:
            for arg in op.operands:
                users[arg].append(op)
        gen._cast_users = users
        gen._cast_order = {op: i for i, op in enumerate(gen.ops)}
    value = cast
    for _ in range(12):
        users = gen._cast_users[value]
        if len(users) != 1 or users[0].block != cast.block:
            return
        op = users[0]
        args = list(op.operands)
        if op.opcode == "select":
            cond, yes, no = args
            index = gen._cast_order.get(cond)
            if index is None:
                if cond not in gen.args:
                    return
            elif index >= gen._cast_order[cast] or gen.ops[index].block != cast.block:
                return
            if cond == value:
                return
            return gen.value(cond) if value == yes else f"!({gen.value(cond)})"
        if op.opcode == "call":
            if not args[-1].name.startswith(
                ("llvm.smin.", "llvm.smax.", "llvm.umin.", "llvm.umax.")
            ):
                return
        elif op.opcode not in (
            "add",
            "sub",
            "mul",
            "and",
            "or",
            "xor",
            "sext",
            "zext",
            "trunc",
        ):
            return
        value = op
