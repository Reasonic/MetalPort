"""Static planning and in-memory execution of trusted Python inference scripts."""
import ast
from contextlib import contextmanager
from importlib.machinery import PathFinder, SourceFileLoader
import os
from pathlib import Path
import re
import sys
import tokenize
import tomllib
from types import ModuleType

from .audit import IGNORE, ROUTES, reason
from .extensions import extension, filtered_activation_loader, fingerprint

_HELPER = "_metalport_placement"
_RUNTIME = {"torch.load", "torch.cuda.empty_cache", "torch.cuda.synchronize",
            "torch.cuda.ipc_collect", "torch.cuda.current_device",
            "torch.nn.DataParallel", "torch.nn.parallel.DataParallel",
            "torch.nn.functional.grid_sample",
            "torch.cuda.manual_seed", "torch.cuda.manual_seed_all",
            "torch.autocast", "torch.amp.autocast", "torch.cuda.amp.autocast",
            "torch.hub.load_state_dict_from_url", "torch.utils.model_zoo.load_url"}
_IGNORE = IGNORE | {"site-packages", "dist-packages", ".tox", ".nox", ".eggs"}
_NATIVE = {".cu", ".cuh", ".ptx", ".cubin", ".fatbin"}


class Plan(ast.NodeTransformer):
    """Use the same import and call rules for prepare and run."""
    def __init__(self, tree, placement="dynamic"):
        self.placement = placement
        self.events = []
        self.aliases = {}
        self.helper = _HELPER
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        names.update(n.arg for n in ast.walk(tree) if isinstance(n, ast.arg))
        names.update(n.asname or n.name for n in ast.walk(tree) if isinstance(n, ast.alias))
        while self.helper in names:
            self.helper += "_"
        self.needs_helper = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                for a in node.names:
                    self.aliases[a.asname or a.name] = node.module + "." + a.name

    def note(self, node, kind, action):
        self.events.append(dict(line=node.lineno, kind=kind, action=action))

    def qualified(self, node):
        if isinstance(node, ast.Name):
            return self.aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return self.qualified(node.value) + "." + node.attr
        return ""

    def helper_call(self, node, method, args):
        self.needs_helper = True
        helper = ast.Attribute(ast.Name(self.helper, ast.Load()), method, ast.Load())
        return ast.copy_location(ast.Call(helper, args, []), node)

    def visit_ImportFrom(self, node):
        if node.level or not node.module:
            return node
        source = node.module
        if source in ROUTES:
            target, supported = ROUTES[source]
            if all(a.name in supported for a in node.names):
                self.note(node, "adapter", f"{source} -> {target}")
                node.module = target
                return node
        for a in node.names:
            full = source + "." + a.name
            if full in _RUNTIME or full in {"torch.cuda", "torch.cuda.is_available"}:
                continue
            if msg := reason(full):
                self.note(node, "review", f"{full}: {msg}")
        return node

    def visit_Import(self, node):
        for a in node.names:
            if a.name in ROUTES and (a.asname or "." not in a.name):
                target, _ = ROUTES[a.name]
                self.note(node, "adapter", f"{a.name} -> {target} (supported symbols only)")
                a.asname = a.asname or a.name
                a.name = target
            elif a.name != "torch.cuda" and (msg := reason(a.name)):
                self.note(node, "review", f"{a.name}: {msg}")
        return node

    def visit_Attribute(self, node):
        # An importable adapter may implement only a subset of the source module.
        if isinstance(node.value, ast.Name):
            module = self.aliases.get(node.value.id)
            if module in ROUTES and node.attr not in ROUTES[module][1]:
                self.note(node, "review", f"Unsupported adapter symbol {module}.{node.attr}")
        return self.generic_visit(node)

    def visit_If(self, node):
        # Only treat a pure device choice (optionally seeded) as placement.
        # Never force general CUDA capability or native-extension guards.
        def target(stmt, choices):
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and isinstance(stmt.value, ast.Call) and self.qualified(stmt.value.func) == "torch.device"
                    and not stmt.value.keywords and len(stmt.value.args) == 1
                    and isinstance(stmt.value.args[0], ast.Constant) and stmt.value.args[0].value in choices):
                return stmt.targets[0].id

        if (isinstance(node.test, ast.Call) and not node.test.args and not node.test.keywords
                and self.qualified(node.test.func) == "torch.cuda.is_available" and len(node.orelse) == 1):
            name = target(node.orelse[0], ("cpu",))
            if (name and target(node.body[-1], ("cuda", "cuda:0")) == name
                    and all(isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                            and self.qualified(s.value.func) in ("torch.cuda.manual_seed", "torch.cuda.manual_seed_all")
                            for s in node.body[:-1])):
                self.note(node, "device", "Use the selected accelerator for a device assignment")
                node.test = self.helper_call(node.test, "use_accelerator", [node.test.func])
        return self.generic_visit(node)

    def visit_IfExp(self, node):
        # A device selection is different from a CUDA-specific feature guard.
        if (isinstance(node.test, ast.Call) and not node.test.args and not node.test.keywords
                and self.qualified(node.test.func) == "torch.cuda.is_available"
                and isinstance(node.body, ast.Constant) and node.body.value in ("cuda", "cuda:0")
                and isinstance(node.orelse, ast.Constant) and node.orelse.value == "cpu"):
            self.note(node, "device", "Use the selected device for the CUDA/CPU choice")
            return self.helper_call(node, "select_device", [node.test.func, node.body, node.orelse])
        return self.generic_visit(node)

    def visit_Call(self, node):
        name = self.qualified(node.func)
        self.generic_visit(node)
        if name in _RUNTIME:
            self.note(node, "runtime", name)
            node.func = self.helper_call(node.func, "route", [node.func])
        elif name.startswith("torch.cuda.") and name != "torch.cuda.is_available":
            self.note(node, "review", f"Unsupported runtime call {name}")
        elif name == "torch.cuda.is_available":
            self.note(node, "review", "Native CUDA capability guard remains unchanged")
        elif name.startswith(("torch.distributed.", "torch.utils.cpp_extension.", "torch.backends.cuda.")):
            self.note(node, "review", f"Review runtime call {name}")
        elif name in ("torch.Generator", "torch.set_default_device"):
            self.note(node, "review", f"Check device and precision for {name}")
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "cuda":
            self.note(node, "device", "Redirect Tensor/Module.cuda on device 0")
        device = next((arg.value for arg in node.keywords if arg.arg=="device"), None)
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("cuda","to") and node.args:
            device = node.args[0]
        elif name == "torch.device":
            kind = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg=="type"), None)
            if isinstance(kind, ast.Constant) and kind.value == "cuda":
                device = node.args[1] if len(node.args)>1 else next(
                    (k.value for k in node.keywords if k.arg=="index"), None)
            else:
                device = kind
        if isinstance(device, ast.Constant) and type(device.value) is int and device.value != 0:
            self.note(node, "review", f"Unsupported device index {device.value}")
        # UntypedStorage.cuda does not dispatch through TorchFunctionMode.
        # Check the bound method in both modes, including map_location callbacks.
        if isinstance(node.func, ast.Attribute) and node.func.attr == "cuda":
            wrapped = self.helper_call(node, "place", [node.func, *node.args])
            wrapped.keywords = node.keywords
            return wrapped
        if self.placement == "source" and name not in _RUNTIME:
            direct = name == "torch.device" or (
                isinstance(node.func, ast.Attribute) and (node.func.attr == "to" or
                    (node.func.attr == "type" and bool(node.args or node.keywords))))
            if direct or any(k.arg in ("device", None) for k in node.keywords):
                method = "place" if direct else "place_keyword"
                wrapped = self.helper_call(node, method, [node.func, *node.args])
                wrapped.keywords = node.keywords
                return wrapped
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            if node.value in ("cuda","cuda:0"):
                self.note(node, "device", "Only supported PyTorch placement calls are redirected")
            elif re.fullmatch(r"cuda:[0-9]+|nccl", node.value):
                self.note(node, "review", f"Unsupported device or backend {node.value!r}")
        return node


def transform(path, project=None, *, placement="dynamic"):
    with tokenize.open(path) as stream:
        source = stream.read()
    if filtered_activation_loader(path, source):
        code = compile("from metalport.aliasfree import load", str(path), "exec", dont_inherit=True)
        return code, [dict(line=1, kind="adapter", action="CUDA -> filtered Snake activation")]
    kernel = extension(source)
    if kernel:
        label, exports = kernel
        code = compile(f"from metalport.motion import {exports}", str(path), "exec", dont_inherit=True)
        return code, [dict(line=1, kind="adapter", action=f"CuPy -> {label}")]
    tree = ast.parse(source, filename=str(path))
    plan = Plan(tree, placement)
    # This reviewed graph dispatcher has a complete eager branch. Its two
    # timing events have no consumers when enable_timing is false. Do not
    # infer these properties from a flag or method name in unknown programs.
    if ("update_graph_cache" in source and "torch.cuda.CUDAGraph" in source and
            fingerprint(source) == "4e61268d100318cf4d5c9fb57b1a1af088df6b2a95a81bdd4ca4d1e69788a36c"):
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "decode")
        option = plan.helper_call(fn, "eager_graph_option", [ast.Name("cg", ast.Load()),
                                                             ast.Name("enable_timing", ast.Load())])
        fn.body.insert(1, ast.copy_location(ast.Assign([ast.Name("cg", ast.Store())], option), fn))
        for stmt in fn.body:
            if (isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call)
                    and plan.qualified(stmt.value.func) == "torch.cuda.Event"):
                stmt.value = ast.copy_location(ast.Constant(None), stmt.value)
        plan.note(fn, "adapter", "Use reviewed eager decoding without CUDA graph capture or event timing")
    plan.visit(tree)
    if project is not None:
        check_imports(tree, plan, path, project)
    if plan.needs_helper:
        index = 1 if ast.get_docstring(tree) is not None else 0
        while index < len(tree.body) and isinstance(tree.body[index], ast.ImportFrom) and tree.body[index].module == "__future__":
            index += 1
        tree.body.insert(index, ast.Import([ast.alias("metalport.placement", plan.helper)]))
    ast.fix_missing_locations(tree)
    return compile(tree, str(path), "exec", dont_inherit=True), sorted(plan.events, key=lambda e:e["line"])


def check_imports(tree, plan, path, project):
    """Check top-level package presence without executing package initializers."""
    search = [str(path.parent), str(project), str(project/"src"), *sys.path]
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                directory = path.parent
                for _ in range(node.level-1):
                    directory = directory.parent
                if not (directory/"__init__.py").exists():
                    plan.note(node,"review","Verify package context for relative import")
                continue
            names = [node.module]
        else:
            continue
        if "metalport.deform" in names:
            names.append("torchvision")
        for name in names:
            top = name.split(".")[0]
            if top in seen or top in sys.stdlib_module_names or top == "metalport":
                continue
            seen.add(top)
            if PathFinder.find_spec(top, search) is None:
                plan.note(node, "review", f"Missing top-level package {top} (may be optional)")


def manifest(path):
    text = path.read_text(encoding="utf-8")
    if path.name == "pyproject.toml":
        data = tomllib.loads(text)
        project = data.get("project", {})
        deps = list(project.get("dependencies", [])) + list(data.get("build-system", {}).get("requires", []))
        for extra in project.get("optional-dependencies", {}).values():
            deps.extend(extra)
    else:
        deps = text.splitlines()
    for dep in deps:
        if match := re.match(r"\s*([\w.-]+)", dep):
            name = match.group(1).lower().replace("-", "_")
            if reason(name) or name.startswith(("nvidia_", "cupy_", "cuda_", "mmcv", "flash_attn", "torch_cuda")):
                yield dict(kind="review", line=None, action=f"Check package {name} before installation. Only specific imports can be routed.")


def prepare(root):
    """Read source and dependency manifests without importing the target or Torch."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    if root.is_dir():
        def fail(exc):
            raise exc

        def files():
            for parent, dirs, names in os.walk(root, onerror=fail):
                dirs[:] = sorted(d for d in dirs if d not in _IGNORE and not d.startswith(".venv"))
                for name in sorted(names):
                    yield Path(parent)/name
        paths = files()
    else:
        paths = [root]
    checked, findings = 0, []
    for path in paths:
        if path.is_symlink() or not path.is_file():
            continue
        rel = str(path.relative_to(root)) if root.is_dir() else path.name
        try:
            if path.suffix == ".py":
                _, events = transform(path, root if root.is_dir() else root.parent)
            elif path.suffix.lower() in _NATIVE:
                events = [dict(kind="review", line=1, action="Native CUDA code needs a replacement")]
            elif path.name=="pyproject.toml" or path.match("requirements*.txt"):
                events = list(manifest(path))
            else:
                continue
        except (OSError, UnicodeError, SyntaxError, ValueError) as exc:
            events = [dict(kind="review", line=getattr(exc, "lineno", None), action=str(exc))]
        checked += 1
        findings.extend(dict(file=rel, **event) for event in events)
    return dict(files_checked=checked, findings=findings,
                review_count=sum(f["kind"]=="review" for f in findings))


class LocalSource(SourceFileLoader):
    def __init__(self, name, path, active):
        super().__init__(name, str(path))
        self.active = active

    def get_code(self, fullname):
        # Never read or persist a .pyc containing a different execution policy.
        code, events = transform(Path(self.path), placement=self.active.placement)
        if events:
            self.active.files[str(Path(self.path).relative_to(self.active.root))] = events
        return code


class ProjectFinder:
    def __init__(self, root, active):
        self.root, self.active = root, active

    def find_spec(self, fullname, path=None, target=None):
        from .placement import _active
        if _active.get() is not self.active or fullname.split(".")[0] in {"metalport", "torch"}:
            return None
        spec = PathFinder.find_spec(fullname, path)
        if not spec or not isinstance(spec.loader, SourceFileLoader):
            return None
        origin = Path(spec.origin).resolve()
        if not origin.is_relative_to(self.root):
            return None
        if _IGNORE.intersection(origin.relative_to(self.root).parts):
            return None
        spec.loader = LocalSource(fullname, origin, self.active)
        return spec


@contextmanager
def local_sources(root, active):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    active.root = root
    finder = ProjectFinder(root, active)
    sys.meta_path.insert(sys.meta_path.index(PathFinder), finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)


def run_script(path, arguments, device="mps", root=None, *, placement="dynamic", tune_metal=False,
               exact_fp32_inputs=False):
    """Execute one trusted entry point with normal script arguments and __file__."""
    from . import enable
    entry = Path(path).resolve(strict=True)
    root = Path(root).resolve(strict=True) if root else entry.parent
    if not entry.is_file() or entry.suffix != ".py" or not entry.is_relative_to(root):
        raise ValueError("Choose a .py entry point inside the project root")
    with enable(device, root=root, placement=placement, tune_metal=tune_metal,
                exact_fp32_inputs=exact_fp32_inputs) as active:
        module = ModuleType("__main__")
        module.__file__ = str(entry)
        module.__loader__ = LocalSource("__main__", entry, active)
        old_argv, old_path, old_main = sys.argv, sys.path, sys.modules["__main__"]
        try:
            sys.argv = [str(entry), *arguments]
            sys.path = [str(entry.parent), str(root), *old_path]
            sys.modules["__main__"] = module
            try:
                module.__loader__.exec_module(module)
            except SystemExit as exit:
                if exit.code not in (None, 0):
                    raise
        finally:
            sys.argv, sys.path, sys.modules["__main__"] = old_argv, old_path, old_main
        report = dict(device=device, calls=dict(active.counts), files=active.files)
        if placement != "dynamic":
            report["placement"] = placement
        if active.choices is not None:
            report["kernel_trials"] = active.choices.reports
        return report
