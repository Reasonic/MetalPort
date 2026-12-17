"""Resolve bounded local source lists in declarative torch extension builds."""

import ast
from pathlib import Path
import re

from .ir import require
from ..runtime import Unsupported


def local(folder, file):
    require(type(file) is str and 0 < len(file) <= 512)
    path = folder
    for part in file.split("/"):
        require(
            re.fullmatch(r"[A-Za-z_0-9][A-Za-z_0-9.-]*", part), "Invalid project source"
        )
        path = path / part
        require(not path.is_symlink(), "Linked extension source")
    return path


def options(path, tree, setup, args):
    """Interpret literals and local path operations. No Python calls from setup.py."""
    names = {}
    imports = {}
    body = []
    for stmt in tree.body:
        if stmt is setup:
            break
        if (
            isinstance(stmt, ast.If)
            and ast.unparse(stmt.test) == "os.name == 'posix'"
            and any(
                isinstance(s, ast.Import)
                and any(a.name == "os" and not a.asname for a in s.names)
                for s in body
            )
            and not any(
                isinstance(n, ast.Name)
                and n.id == "os"
                and isinstance(n.ctx, ast.Store)
                for s in body
                for n in ast.walk(s)
            )
        ):
            body.extend(stmt.body)
        else:
            body.append(stmt)
    for stmt in body:
        if stmt is setup:
            break
        if isinstance(stmt, ast.Import):
            for item in stmt.names:
                imports[item.asname or item.name.split(".")[0]] = (
                    item.name if item.asname else item.name.split(".")[0]
                )
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            names[stmt.targets[0].id] = stmt.value
    budget = 256

    def read(node):
        nonlocal budget
        budget -= 1
        require(budget >= 0, "Extension path expression exceeds limit")
        if isinstance(node, ast.Name):
            if node.id == "__file__":
                return path.name
            require(
                node.id in names and names[node.id].lineno < node.lineno,
                "Unknown build variable",
            )
            return read(names[node.id])
        if isinstance(node, ast.ListComp) and imports.get("os") == "os":
            if len(node.generators) == 1:
                loop = node.generators[0]
                fn = node.elt
                require(
                    isinstance(loop.target, ast.Name)
                    and not loop.ifs
                    and not loop.is_async
                    and isinstance(fn, ast.Call)
                    and ast.unparse(fn.func) == "os.path.join"
                    and not fn.keywords
                    and 2 <= len(fn.args) <= 8
                    and isinstance(fn.args[-1], ast.Name)
                    and fn.args[-1].id == loop.target.id
                    and loop.target.id not in names
                    and loop.target.id not in ("os", "__file__")
                )
                files = read(loop.iter)
                prefix = [read(v) for v in fn.args[:-1]]
                require(
                    type(files) is list
                    and 1 <= len(files) <= 24
                    and all(type(v) is str for v in prefix + files)
                    and all(files)
                    and all(not Path(v).is_absolute() for v in prefix + files)
                )
                return [
                    str(
                        local(
                            path.parent, "/".join(v for v in prefix + [f] if v)
                        ).relative_to(path.parent)
                    )
                    for f in files
                ]
            return walk(path.parent, node, read)
        if isinstance(node, ast.Constant) and node.value is None:
            return None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            a, b = read(node.left), read(node.right)
            require(type(a) is type(b) is list and len(a) + len(b) <= 24)
            return a + b
        if isinstance(node, ast.Call) and not node.keywords:
            fn = ast.unparse(node.func).split(".")
            require(fn[0] in imports, "Unknown build helper")
            op = ".".join([imports[fn[0]], *fn[1:]])
            values = [read(a) for a in node.args]
            require(
                1 <= len(values) <= 16
                and all(type(s) is str and len(s) <= 512 for s in values)
            )
            if op == "os.path.join":
                require(all(not s.startswith("/") for s in values))
                return "/".join(s for s in values if s)
            if op == "os.path.dirname" and len(values) == 1:
                return values[0].rpartition("/")[0]
            if op == "os.path.abspath" and values == [path.name]:
                # All paths are relative to the directory containing setup.py.
                return path.name
            if op == "glob.glob" and len(values) == 1:
                base, _, pattern = values[0].rpartition("/")
                require(
                    pattern in ("*.cu", "*.cpp") and not values[0].startswith("/"),
                    "Expected a local source glob",
                )
                folder = local(path.parent, base) if base else path.parent
                require(folder.is_dir())
                files = []
                for i, entry in enumerate(folder.iterdir()):
                    require(i < 4096, "Directory scan exceeds limit")
                    if entry.name.startswith(".") or entry.suffix != pattern[1:]:
                        continue
                    require(
                        not entry.is_symlink() and entry.is_file() and len(files) < 24,
                        "Invalid source match",
                    )
                    files.append(str(entry.relative_to(path.parent)))
                return sorted(files)
            raise Unsupported("Unsupported extension build helper")
        if isinstance(node, (ast.List, ast.Tuple)):
            return [read(n) for n in node.elts]
        if isinstance(node, ast.Dict):
            return {read(k): read(v) for k, v in zip(node.keys, node.values)}
        require(
            isinstance(node, ast.Constant) and type(node.value) is str,
            "Expected literal build option",
        )
        return node.value

    # Refuse to infer lists that can be reassigned or mutated between
    # definition and use. Inspect only the names used by this declaration.
    used = set()

    def collect(node):
        for ref in ast.walk(node):
            if isinstance(ref, ast.Name) and ref.id in names and ref.id not in used:
                require(len(used) < 64, "Too many build variables")
                used.add(ref.id)
                collect(names[ref.id])

    for arg in args.values():
        collect(arg)
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and node.id in used:
                if isinstance(node.ctx, ast.Store):
                    require(
                        isinstance(stmt, ast.Assign)
                        and stmt.value is names[node.id]
                        and node is stmt.targets[0],
                        "Reassigned build variable",
                    )
                if isinstance(node.ctx, ast.Load):
                    require(
                        isinstance(stmt, ast.Assign)
                        and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name)
                        and stmt.value in names.values(),
                        "Mutable build list",
                    )
    return {k: read(v) for k, v in args.items()}


def walk(folder, node, read):
    """Recognize a recursive source list and enumerate regular files locally."""
    require(len(node.generators) == 2, "Expected nested directory enumeration")
    outer, inner = node.generators
    require(
        not outer.ifs
        and not outer.is_async
        and not inner.is_async
        and isinstance(outer.target, ast.Tuple)
        and len(outer.target.elts) == 3
        and all(isinstance(v, ast.Name) for v in outer.target.elts)
        and isinstance(inner.target, ast.Name)
        and len(inner.ifs) == 1
    )
    root, dirs, files = [v.id for v in outer.target.elts]
    file = inner.target.id
    require(
        len({root, dirs, files, file, "os"}) == 5 and ast.unparse(inner.iter) == files
    )
    call = outer.iter
    require(
        isinstance(call, ast.Call)
        and ast.unparse(call.func) == "os.walk"
        and len(call.args) == 1
        and not call.keywords
        and ast.unparse(node.elt) == f"os.path.join({root}, {file})"
    )
    suffixes = set()
    test = inner.ifs[0]
    for cond in (
        test.values
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or)
        else [test]
    ):
        require(
            isinstance(cond, ast.Call)
            and ast.unparse(cond.func) == file + ".endswith"
            and len(cond.args) == 1
            and not cond.keywords
        )
        value = read(cond.args[0])
        suffixes.update(value if type(value) is list else [value])
    require(suffixes == {".cpp", ".cu"}, "Unsupported source extensions")
    base = local(folder, read(call.args[0]))
    require(base.is_dir())
    pending = [base]
    files = []
    visited = 0
    while pending:
        here = pending.pop()
        for child in here.iterdir():
            visited += 1
            require(
                visited <= 4096
                and len(child.relative_to(base).parts) <= 12
                and not child.is_symlink(),
                "Linked or excessive source tree",
            )
            if child.is_dir():
                pending.append(child)
            elif child.suffix in suffixes:
                require(child.is_file() and len(files) < 24)
                files.append(str(child.relative_to(folder)))
    return sorted(files)
