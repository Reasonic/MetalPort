"""Recognize CUDA preconditions on direct FlashAttention forwarding wrappers."""

import ast


def checks(tree, routes):
    # Only imports we actually translate. Verify the binding again at runtime
    # (an optional import can fail or a local name can shadow the adapter).
    imports = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and not node.level
            and node.module in routes
        ):
            target, symbols = routes[node.module]
            if target == "metalport.attention" and all(
                a.name in symbols for a in node.names
            ):
                imports.update(
                    (a.asname or a.name, a.name)
                    for a in node.names
                    if a.name.endswith("_func")
                )
    if not imports:
        return {}
    result = {}
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef):
            continue
        body = list(ast.walk(fn))
        if any(
            isinstance(
                n,
                (
                    ast.Lambda,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.Yield,
                    ast.YieldFrom,
                ),
            )
            or (isinstance(n, ast.FunctionDef) and n is not fn)
            for n in body
        ):
            continue
        returns = [n.value for n in body if isinstance(n, ast.Return)]
        if not returns or not all(
            isinstance(c, ast.Call)
            and isinstance(c.func, ast.Name)
            and c.func.id in imports
            for c in returns
        ):
            continue
        if any(
            isinstance(n, ast.Call)
            and n not in returns
            and not (isinstance(n.func, ast.Name) and n.func.id == "isinstance")
            and not (
                isinstance(n.func, ast.Attribute)
                and n.func.attr == "to"
                and len(n.args) == 1
                and not n.keywords
                and ast.unparse(n.args[0]) == "torch.float32"
            )
            for n in body
        ):
            continue
        args = {a.arg for a in fn.args.posonlyargs + fn.args.args}
        args.difference_update(
            n.id
            for n in body
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        )
        bindings = {}
        for call in returns:
            symbol = imports[call.func.id]
            count = 1 if "qkvpacked" in symbol else 2 if "kvpacked" in symbol else 3
            args.intersection_update(
                n.id for n in call.args[:count] if isinstance(n, ast.Name)
            )
            bindings[call.func.id] = symbol
        for statement in fn.body:
            if isinstance(statement, ast.Assert):
                test = statement.test
                terms = (
                    test.values
                    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And)
                    else [test]
                )
                for term in terms:
                    if (
                        isinstance(term, ast.Attribute)
                        and term.attr == "is_cuda"
                        and isinstance(term.value, ast.Name)
                        and term.value.id in args
                    ):
                        result[term] = bindings
    return result
