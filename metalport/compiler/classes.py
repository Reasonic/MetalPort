"""Lower typed pybind fields to explicit host method arguments."""

from copy import deepcopy
import json
import re
import math
from .extension import children, typ, reference, make_host
from .ir import require
from ..runtime import Unsupported


def label(node):
    while node["kind"] == "ImplicitCastExpr":
        (node,) = children(node)
    require(node["kind"] == "StringLiteral")
    s = json.loads(node["value"])
    require(s.isidentifier() and not s.startswith("_"), "Expected public binding")
    return s


def parse(call, tree):
    chain = []
    (node,) = children(call)
    while node["kind"] == "CXXMemberCallExpr":
        method, *args = children(node)
        require(
            method["kind"] == "MemberExpr"
            and method["name"] == "def"
            and len(chain) < 32
        )
        chain.append(args)
        (node,) = children(method)
    require(node["kind"] == "MaterializeTemporaryExpr")
    (obj,) = children(node)
    match = re.fullmatch(r"pybind11::class_<(\w+)>", typ(obj))
    require(match and obj["kind"] == "CXXTemporaryObjectExpr")
    module, public = children(obj)
    require(typ(module) == "mp_module")
    (record,) = [
        n
        for n in children(tree)
        if n["kind"] == "CXXRecordDecl"
        and n.get("completeDefinition")
        and n.get("name") == match[1]
    ]
    require(
        not record.get("bases")
        and not record.get("isUnion")
        and record.get("tagUsed") in ("class", "struct")
    )
    decls = [n for n in children(record) if not n.get("isImplicit")]
    require(
        all(
            n["kind"]
            in ("CXXConstructorDecl", "CXXMethodDecl", "FieldDecl", "AccessSpecDecl")
            and not n.get("virtual")
            for n in decls
        ),
        "Unsupported class lifetime or storage",
    )
    (ctor,) = [n for n in decls if n["kind"] == "CXXConstructorDecl"]
    params = [n for n in children(ctor) if n["kind"] == "ParmVarDecl"]
    (init,) = chain.pop()
    kinds = tuple(map(typ, params))
    require(
        0 < len(params) <= 16
        and all(k in ("int", "bool", "float", "torch::Tensor") for k in kinds)
    )
    require(
        init["kind"] == "CXXTemporaryObjectExpr"
        and typ(init) == "pybind11::init<" + ", ".join(kinds) + ">"
        and not children(init)
    )
    fields = {n["id"]: n for n in decls if n["kind"] == "FieldDecl"}
    require(
        len(fields) == len(params)
        and all(not n.get("mutable") and not children(n) for n in fields.values())
    )
    body = children(ctor)[-1]
    require(
        body["kind"] == "CompoundStmt" and not children(body),
        "Constructor must only initialize fields",
    )
    owned = set()
    mapping = {}
    for entry in children(ctor)[len(params) : -1]:
        require(entry["kind"] == "CXXCtorInitializer")
        field = entry["anyInit"]["id"]
        (arg,) = children(entry)
        while arg["kind"] in ("CXXConstructExpr", "ImplicitCastExpr"):
            require(arg.get("castKind") in (None, "NoOp", "LValueToRValue"))
            (arg,) = children(arg)
        clone = arg["kind"] == "CXXMemberCallExpr"
        if clone:
            (member,) = children(arg)
            require(
                member["kind"] == "MemberExpr"
                and member["name"] == "clone"
                and typ(fields[field]) == "torch::Tensor"
            )
            (arg,) = children(member)
            if arg["kind"] == "ImplicitCastExpr":
                require(arg["castKind"] == "NoOp")
                (arg,) = children(arg)
        require(arg["kind"] == "DeclRefExpr")
        key = reference(arg)["id"]
        (param,) = [p for p in params if p["id"] == key]
        require(typ(fields[field]) == typ(param))
        if clone:
            owned.add(params.index(param))
        mapping[field] = param
    require(
        set(mapping) == set(fields)
        and len({v["id"] for v in mapping.values()}) == len(params)
    )

    def rewrite(node):
        if node["kind"] == "MemberExpr" and node.get("referencedMemberDecl") in mapping:
            (owner,) = children(node)
            require(owner["kind"] == "CXXThisExpr")
            param = mapping[node["referencedMemberDecl"]]
            return dict(
                kind="DeclRefExpr",
                type=node["type"],
                referencedDecl=dict(
                    id=param["id"], kind="ParmVarDecl", type=param["type"]
                ),
            )
        require(node["kind"] != "CXXThisExpr", "Opaque use of this")
        return {**node, "inner": [rewrite(c) for c in children(node)]}

    def setter(method):
        """Map straight-line field replacements to constructor argument slots."""
        *args, body = children(method)
        require(body["kind"] == "CompoundStmt" and 0 < len(args) <= len(params))
        require(all(a["kind"] == "ParmVarDecl" and not children(a) for a in args))
        slots = {}
        for stmt in children(body):
            if stmt["kind"] == "CXXOperatorCallExpr":
                op, lhs, rhs = children(stmt)
                require(
                    reference(op)["name"] == "operator=" and typ(lhs) == "torch::Tensor"
                )
            else:
                require(stmt["kind"] == "BinaryOperator" and stmt["opcode"] == "=")
                lhs, rhs = children(stmt)
            require(lhs["kind"] == "MemberExpr")
            (owner,) = children(lhs)
            require(owner["kind"] == "CXXThisExpr")
            field = mapping[lhs["referencedMemberDecl"]]
            while rhs["kind"] == "ImplicitCastExpr":
                require(rhs["castKind"] in ("NoOp", "LValueToRValue"))
                (rhs,) = children(rhs)
            require(rhs["kind"] == "DeclRefExpr")
            key = reference(rhs)["id"]
            (arg,) = [a for a in args if a["id"] == key]
            require(typ(field) == typ(arg) and key not in slots)
            slots[key] = params.index(field)
        require(len(set(slots.values())) == len(args))
        return tuple(slots[a["id"]] for a in args)

    methods = {}
    setters = {}
    for name, target in reversed(chain):
        key = label(name)
        (method,) = [
            n
            for n in decls
            if n["kind"] == "CXXMethodDecl" and n["id"] == reference(target)["id"]
        ]
        require(key not in methods and key not in setters, "Duplicate class binding")
        if typ(method).startswith("void (") and typ(method).endswith(")"):
            setters[key] = setter(method)
            continue
        require(
            typ(method).endswith(") const")
            and typ(method).startswith("torch::Tensor ("),
            "Expected unique const tensor method",
        )
        fn = rewrite(method)
        fn["inner"] = deepcopy(params) + fn["inner"]
        methods[key] = fn
    require(methods)
    return label(public), (kinds, methods, setters, owned)


def extract(tree, nodes):
    classes = {}
    for bind in [n for n in nodes if n.get("name") == "mp_bind"]:
        body = children(bind)[-1]
        keep = []
        for call in children(body):
            if call["kind"] != "ExprWithCleanups" or not typ(call).startswith(
                "pybind11::class_<"
            ):
                keep.append(call)
                continue
            try:
                public, plan = parse(call, tree)
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise Unsupported("Unsupported pybind class declaration") from exc
            require(public not in classes)
            classes[public] = plan
            nodes.extend(plan[1].values())
        body["inner"] = keep
    return classes


def build(plan, devices, ir, nodes):
    from .queues import session

    kinds, methods, setters, owned = plan
    programs = {name: make_host(fn, devices, ir, nodes) for name, fn in methods.items()}

    def validate(values):
        import torch

        for kind, arg in zip(kinds, values, strict=True):
            if kind == "torch::Tensor":
                require(
                    type(arg) is torch.Tensor and arg.is_mps and not arg.requires_grad,
                    "Expected MPS inference tensor",
                )
            else:
                require(type(arg) is {"float": float, "int": int, "bool": bool}[kind])
                if kind == "float":
                    require(math.isfinite(arg) and abs(arg) <= 3.40282346e38)
                if kind == "int":
                    require(-(2**31) <= arg < 2**31)

    def create(*args):
        from types import SimpleNamespace
        import weakref

        state = weakref.ref(session())
        require(len(kinds) == len(args), "Wrong constructor arity")
        validate(args)
        args = tuple(x.clone() if i in owned else x for i, x in enumerate(args))

        def bind(fn):
            def invoke(*values):
                require(
                    session() is state(),
                    "Class instance outside its originating session",
                )
                return fn(*args, *values)

            return invoke

        def setter(slots):
            def replace(*values):
                nonlocal args
                require(session() is state(), "Stale extension object")
                require(len(values) == len(slots), "Wrong setter arity")
                updated = list(args)
                for slot, value in zip(slots, values):
                    updated[slot] = value
                validate(updated)
                args = tuple(updated)

            return replace

        return SimpleNamespace(
            **{k: bind(fn) for k, fn in programs.items()},
            **{k: setter(slots) for k, slots in setters.items()},
        )

    return create
