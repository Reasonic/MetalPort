"""Inspect local CuPy providers without executing project code."""

import ast
from ..cupy_plan import route


def local_bridge(tree, root, path, plan):
    """Recognize local CuPy launch helpers and thin is_cuda dispatchers.

    Resolve imports under the declared root only. Never import a package or
    follow links while planning. A dispatch module must call a local provider
    containing both launch arguments and a verified CuPy factory import.
    """
    from pathlib import Path

    root = Path(root).resolve()
    path = Path(path).resolve()
    seen = set()

    def providers(body, file):
        for node in body:
            if not isinstance(node, ast.ImportFrom) or node.level > 1:
                continue
            base = file.parent if node.level else root
            parts = node.module.split(".") if node.module else []
            for link in node.names:
                name = link.asname or link.name
                if not node.module and name == "*":
                    continue
                target = base.joinpath(*(parts or [link.name]))
                for p in (target.with_suffix(".py"), target / "__init__.py"):
                    if len(seen) >= 32:
                        return
                    if p in seen or root not in p.parents or not p.is_file():
                        continue
                    seen.add(p)
                    try:
                        if p.resolve() != p or p.stat().st_size > 131072:
                            continue
                        code = ast.parse(p.read_bytes())
                    except (OSError, SyntaxError, ValueError, RecursionError):
                        continue
                    yield name, code, p
                    break

    def launch(t):
        return any(
            isinstance(n, ast.Call)
            and {"args", "block", "grid"} <= {kw.arg for kw in n.keywords}
            and any(
                isinstance(v, ast.Attribute) and v.attr == "data_ptr"
                for kw in n.keywords
                if kw.arg == "args"
                for v in ast.walk(kw.value)
            )
            for n in ast.walk(t)
        )

    def factory(t, file):
        for _, module, _ in providers(t.body, file):
            if any(
                isinstance(n, ast.Import)
                and len(n.names) == 1
                and n.names[0].name == "cupy"
                for n in module.body
            ):
                probe = type(plan)(module, plan.placement)
                route(module, probe)
                if probe.cupy and any(
                    isinstance(n, ast.Attribute)
                    and n.attr in ("RawKernel", "RawModule", "compile_with_cache")
                    for n in ast.walk(module)
                ):
                    return True
        return False

    if root not in path.parents:
        return
    if launch(tree):
        found = factory(tree, path)
        marked = {
            node
            for fn in ast.walk(tree)
            if isinstance(fn, ast.FunctionDef)
            and (
                launch(fn)
                or any(
                    isinstance(c, ast.Attribute) and c.attr == "apply"
                    for c in ast.walk(fn)
                )
            )
            for node in ast.walk(fn)
            if isinstance(node, ast.Attribute) and node.attr == "is_cuda"
        }
    else:
        calls = {
            n.func.value.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
        }
        found = False
        for name, module, file in providers(tree.body, path):
            if name not in calls:
                continue
            if launch(module) and factory(module, file):
                found = True
                break
            if file.name == "__init__.py" and any(
                launch(t) and factory(t, p) for _, t, p in providers(module.body, file)
            ):
                found = True
                break
        marked = (
            {
                node
                for fn in tree.body
                if isinstance(fn, ast.FunctionDef)
                and any(
                    isinstance(c, ast.Call)
                    and isinstance(c.func, ast.Attribute)
                    and isinstance(c.func.value, ast.Name)
                    and c.func.value.id == name
                    for c in ast.walk(fn)
                )
                for node in ast.walk(fn)
                if isinstance(node, ast.Attribute) and node.attr == "is_cuda"
            }
            if found
            else set()
        )
    if found:
        plan.cupy_checks = marked
        plan.cupy = True
        plan.note(tree.body[0], "adapter", "CuPy kernel factory in a local module")


def placement_flags(tree, plan):
    """Recognize local factory switches whose only difference is .cuda()."""
    from copy import deepcopy

    class Strip(ast.NodeTransformer):
        def visit_Call(self, n):
            if (
                isinstance(n.func, ast.Attribute)
                and n.func.attr == "cuda"
                and not n.args
                and not n.keywords
            ):
                return self.visit(n.func.value)
            return self.generic_visit(n)

    targets = {}
    for fn in tree.body:
        if (
            not isinstance(fn, ast.FunctionDef)
            or fn.decorator_list
            or fn.args.posonlyargs
        ):
            continue
        flags = [i for i, arg in enumerate(fn.args.args) if arg.arg == "is_cuda"]
        if not flags or not fn.body or not isinstance(fn.body[0], ast.If):
            continue
        cond = fn.body[0]
        if (
            not isinstance(cond.test, ast.Name)
            or cond.test.id != "is_cuda"
            or not cond.orelse
        ):
            continue
        if (
            sum(isinstance(n, ast.Name) and n.id == "is_cuda" for n in ast.walk(fn))
            != 1
        ):
            continue
        yes = ast.Module(cond.body, [])
        no = ast.Module(cond.orelse, [])
        if ast.dump(yes) != ast.dump(no) and ast.dump(
            Strip().visit(deepcopy(yes))
        ) == ast.dump(no):
            targets[fn.name] = flags[0]
    for call in ast.walk(tree):
        if (
            not isinstance(call, ast.Call)
            or not isinstance(call.func, ast.Name)
            or call.func.id not in targets
        ):
            continue
        i = targets[call.func.id]
        if (
            len(call.args) > i
            and isinstance(call.args[i], ast.Attribute)
            and call.args[i].attr == "is_cuda"
        ):
            arg = call.args[i]
            call.args[i] = plan.helper_call(arg, "kernel_device", [arg.value])
            plan.note(call, "device", "Local tensor factory placement flag")


def argument_packers(tree,plan,alias):
    """Keep tensor owners in guarded Tensor/ndarray argument packers."""
    # Only adjust metadata under a positive, typed array guard.
    numpy={a.asname or a.name for n in tree.body if isinstance(n,ast.Import)
           for a in n.names if a.name=="numpy"}
    for guard in ast.walk(tree):
        if not isinstance(guard,ast.If) or not isinstance(guard.test,ast.Call):
            continue
        test=guard.test
        if len(test.args)!=2 or not isinstance(test.args[0],ast.Name):
            continue
        item=test.args[0].id
        if ast.unparse(test)!=f'isinstance({item}, {alias}.ndarray)':
            continue
        for stmt in guard.body:
            if isinstance(stmt,ast.Return) and stmt.value and ast.unparse(stmt.value)==item+'.device.id':
                stmt.value=plan.helper_call(stmt.value,'kernel_device_index',[stmt.value.value.value])
            if isinstance(stmt,ast.Assert) and isinstance(stmt.test,ast.Compare):
                v=stmt.test.left
                if ast.unparse(v)==item+'.device.id':
                    stmt.test.left=plan.helper_call(v,'kernel_device_index',[v.value.value])
            while isinstance(stmt,ast.If) and isinstance(stmt.test,ast.Compare):
                cond=stmt.test
                if ast.unparse(cond.left)==item+'.dtype' and len(cond.comparators)==1:
                    rhs=cond.comparators[0]
                    if isinstance(rhs,ast.Attribute) and isinstance(rhs.value,ast.Name) and rhs.value.id in numpy and rhs.attr=='int':
                        rhs.attr='int_'
                stmt=stmt.orelse[0] if len(stmt.orelse)==1 else None
    for fn in ast.walk(tree):
        if not isinstance(fn,ast.FunctionDef):
            continue
        if len(fn.body)<3:
            continue
        init,loop,ret=fn.body[-3:]
        if not (isinstance(init,ast.Assign) and len(init.targets)==1
                and isinstance(init.targets[0],ast.Name) and ast.unparse(init.value)=='[]'
                and isinstance(ret,ast.Return) and ret.value is not None):
            continue
        target=init.targets[0].id
        if ast.unparse(ret.value)!=f'tuple({target})':
            continue
        if isinstance(loop,ast.For) and not loop.orelse:
            if not (isinstance(loop.target,ast.Name)
                    and ((fn.args.vararg and isinstance(loop.iter,ast.Name) and loop.iter.id==fn.args.vararg.arg)
                         or any(ast.unparse(loop.iter)==arg.arg+'.values()' for arg in fn.args.args))
                    and len(loop.body)==1 and isinstance(loop.body[0],ast.If)):
                continue
            branch=loop.body[0]
            name=loop.target.id
            if not (ast.unparse(branch.test)==f'isinstance({name}, torch.Tensor)'
                    and len(branch.orelse)==1 and isinstance(branch.orelse[0],ast.If)
                    and ast.unparse(branch.orelse[0].test)==f'isinstance({name}, {alias}.ndarray)'):
                continue
            arrays=branch.orelse[0]
            if not (branch.body and arrays.body
                    and ast.unparse(branch.body[-1])==f'{target}.append({name}.data_ptr())'
                    and ast.unparse(arrays.body[-1])==f'{target}.append({name})'
                    and sum(isinstance(x,ast.Name) and x.id==target for x in ast.walk(loop))==2):
                continue
            stmt=branch.body[-1]
            v=stmt.value.args[0]
            stmt.value.args[0]=plan.helper_call(v,'resident_owner',[v.func.value])
            plan.note(stmt,'adapter','Keep typed owners in CuPy argument packer')
