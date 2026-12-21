"""Static planning and in-memory execution of trusted Python inference scripts."""
import ast
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.machinery import PathFinder, SourceFileLoader
import os
from pathlib import Path
import re
import sys
import tokenize
import tomllib
from types import ModuleType

from . import cupy_plan, vector_plan
from .audit import IGNORE, ROUTES, optional_xformers, reason
from .extensions import extension, filtered_activation_loader, fingerprint, packaged

_aten_exports = ContextVar("metalport_aten_exports", default=None)
_HELPER = "_metalport_placement"
_RUNTIME = {"diffusers.quantizers.gguf.utils.dequantize_gguf_tensor",
            "torch._scaled_mm", "torch.cuda.Event", "torch.cuda.current_stream", "torch.cuda.default_stream",
            "torch.cuda.stream", "torch.cuda.Stream",
            "torch.cuda.memory_allocated", "torch.cuda.memory.memory_allocated",
            "torch.cuda.memory_reserved", "torch.cuda.max_memory_allocated", "torch.cuda.max_memory_reserved",
            "torch.cuda.memory_stats", "torch.cuda.memory.memory_stats",
            "torch.cuda.reset_peak_memory_stats", "torch.cuda.memory.reset_peak_memory_stats",
            "torch.cuda.memory.memory_reserved", "torch.cuda.memory.max_memory_allocated",
            "torch.cuda.memory.max_memory_reserved",
            "torch.load", "torch.cuda.empty_cache", "torch.cuda.synchronize",
            "torch.cuda.ipc_collect", "torch.cuda.current_device",
            "torch.nn.DataParallel", "torch.nn.parallel.DataParallel",
            "torch.constant_pad_nd", "torch.nn.functional.pad", "torch.nn.functional.grid_sample", "torch.nn.functional.scaled_dot_product_attention",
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
        self.optional = optional_xformers(tree) if os.getenv("METALPORT_OPTIONAL_XFORMERS") != "1" else set()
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

        from ._compiler_state import enabled
        self.compiler=enabled()
        self.flash_checks = {}
        if self.compiler:
            from .compiler.flash_guards import checks
            self.flash_checks = checks(tree, ROUTES)
        self.native_graph = self.compiler and os.getenv("METALPORT_MPS_GRAPH") == "1"
        self.cupy=False
        self.registrations={n.value for n in ast.walk(tree) if isinstance(n,ast.Expr)
                            and isinstance(n.value,ast.Call)
                            and self.qualified(n.value.func)=="torch.utils.cpp_extension.load"
                            and any(k.arg=="is_python_module" and isinstance(k.value,ast.Constant)
                                    and k.value.value is False for k in n.value.keywords)}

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
        if source in ("transformers.generation", "transformers.generation.utils"):
            # Transformers 4 aliases both classes to GenerateDecoderOnlyOutput.
            # Keep the original bindings when installed, including older releases.
            legacy = {"GreedySearchDecoderOnlyOutput", "SampleDecoderOnlyOutput"}
            if any(a.name in legacy for a in node.names):
                names = [
                    ast.alias(name="GenerateDecoderOnlyOutput", asname=a.asname or a.name)
                    if a.name in legacy else a for a in node.names
                ]
                fallback = ast.ImportFrom(module=source, names=names, level=0)
                handler = ast.ExceptHandler(type=ast.Name(id="ImportError", ctx=ast.Load()),
                                            name=None, body=[fallback])
                self.note(node, "adapter", "Transformers decoder output aliases")
                return ast.copy_location(ast.Try(body=[node], handlers=[handler],
                                                 orelse=[], finalbody=[]), node)
        if self.compiler and source=='liger_kernel.ops.rms_norm' and all(a.name=='LigerRMSNormFunction' for a in node.names):
            node.module='metalport.compiler.adapters'
            self.note(node,'adapter','Liger RMS normalization')
            return node
        if source in ROUTES and node not in self.optional:
            target, supported = ROUTES[source]
            if all(a.name in supported for a in node.names):
                if (self.compiler and target == "metalport.attention"
                        and all(a.name != "flash_attn_with_kvcache" for a in node.names)):
                    self.note(node, "adapter", "FlashAttention via FX and Metal")
                else:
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
            if a.name in ROUTES and node not in self.optional and (a.asname or "." not in a.name):
                target, _ = ROUTES[a.name]
                self.note(node, "adapter", f"{a.name} -> {target} (supported symbols only)")
                a.asname = a.asname or a.name
                a.name = target
            elif a.name != "torch.cuda" and (msg := reason(a.name)):
                self.note(node, "review", f"{a.name}: {msg}")
        return node

    def visit_Compare(self,node):
        # Older vision projects truncate 0.24 to 0.2 and then import removed APIs.
        if (self.compiler and len(node.ops)==1 and isinstance(node.ops[0],ast.Lt)
                and isinstance(node.left,ast.Call) and isinstance(node.left.func,ast.Name)
                and node.left.func.id=="float" and ast.unparse(node.left)=="float(torchvision.__version__[:3])"
                and isinstance(node.comparators[0],ast.Constant)
                and node.comparators[0].value in (0.5,0.7)):
            self.note(node,"adapter","Compare torchvision major and minor versions")
            return self.helper_call(node,"vision_before",
                    [node.left.args[0].value,ast.Constant(round(10*node.comparators[0].value))])
        return self.generic_visit(node)

    def visit_ClassDef(self,node):
        if (self.cupy and self.compiler and not node.bases and not node.keywords
                and not node.decorator_list and len(node.body)==1):
            field=node.body[0]
            if (isinstance(field,ast.Assign) and len(field.targets)==1
                    and isinstance(field.targets[0],ast.Name) and field.targets[0].id=='ptr'):
                ptr=field.value
                if (isinstance(ptr,ast.Attribute) and ptr.attr=='cuda_stream'
                        and isinstance(ptr.value,ast.Call) and not ptr.value.args and not ptr.value.keywords
                        and self.qualified(ptr.value.func)=='torch.cuda.current_stream'):
                    field.value=ptr.value
        return self.generic_visit(node)

    def visit_Attribute(self, node):
        if node in self.flash_checks:
            bindings = [ast.Tuple([ast.Name(name, ast.Load()), ast.Constant(symbol)], ast.Load())
                        for name, symbol in self.flash_checks[node].items()]
            self.note(node, "adapter", "FlashAttention via FX and Metal")
            return self.helper_call(node, "flash_device", [self.visit(node.value), *bindings])
        if (self.compiler and node.attr=="version" and isinstance(node.value,ast.Call)
                and self.qualified(node.value.func)=="pkg_resources.get_distribution"
                and not node.value.keywords and len(node.value.args)==1):
            return self.helper_call(node,"distribution_version",[node.value.func,self.visit(node.value.args[0])])
        if (self.cupy and node.attr=='is_cuda' and isinstance(node.ctx,ast.Load)
                and (not hasattr(self,'cupy_checks') or node in self.cupy_checks)):
            return self.helper_call(node,'kernel_device',[self.visit(node.value)])
        # An importable adapter may implement only a subset of the source module.
        if isinstance(node.value, ast.Name):
            module = self.aliases.get(node.value.id)
            if module in ROUTES and node.attr not in ROUTES[module][1]:
                self.note(node, "review", f"Unsupported adapter symbol {module}.{node.attr}")
        return self.generic_visit(node)

    def visit_If(self, node):
        # Route a direct CUDA dispatch only when its owner is our loaded extension.
        test = node.test
        if (isinstance(test, ast.Compare) and len(test.ops)==1 and isinstance(test.ops[0],ast.Eq)
                and isinstance(test.comparators[0],ast.Constant) and test.comparators[0].value=="cuda"
                and isinstance(test.left,ast.Attribute) and test.left.attr=="type"
                and isinstance(test.left.value,ast.Attribute) and test.left.value.attr=="device"
                and isinstance(test.left.value.value,ast.Name)
                and len(node.body)==1 and isinstance(node.body[0], (ast.Assign,ast.Return))):
            call=node.body[0].value
            if (isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute)
                    and call.func.attr.endswith("_cuda") and call.args and isinstance(call.args[0],ast.Name)
                    and call.args[0].id==test.left.value.value.id):
                owner=self.qualified(call.func.value)
                if owner and all(part.isidentifier() for part in owner.split(".")):
                    test.left=self.helper_call(test.left,"extension_device",
                        [test.left.value,ast.Constant(owner),ast.Constant(call.func.attr)])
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

    def visit_Subscript(self, node):
        if (isinstance(node.ctx,ast.Load) and (isinstance(node.value,ast.Name)
                or isinstance(node.value,ast.Attribute) and isinstance(node.value.value,ast.Name))
                and isinstance(node.slice,ast.Attribute) and node.slice.attr=="type"
                and (isinstance(node.slice.value,ast.Attribute) and node.slice.value.attr=="device"
                and isinstance(node.slice.value.value,ast.Name)
                or isinstance(node.slice.value,ast.Name) and node.slice.value.id=="device")):
            return self.helper_call(node,"extension_dispatch",[node.value,node.slice.value])
        # Only substitute the projected input result, never manufacture a
        # tuple with a missing grid gradient. Check the callable at runtime.
        call = node.value
        if (isinstance(node.ctx, ast.Load) and isinstance(node.slice, ast.Constant)
                and type(node.slice.value) is int and node.slice.value == 0
                and isinstance(call, ast.Call) and not call.keywords and len(call.args) == 7
                and not any(isinstance(a, ast.Starred) for a in call.args)
                and self.qualified(call.func) == "torch.ops.aten.grid_sampler_2d_backward"):
            self.generic_visit(call)
            self.note(call, "runtime", "Check bilinear grid input projection")
            return self.helper_call(node, "grid_input", [call.func, *call.args])
        return self.generic_visit(node)

    def visit_Call(self, node):
        name = self.qualified(node.func)
        if self.native_graph and name in ("torch.cuda.CUDAGraph", "torch.cuda.graph",
                                          "torch.cuda.graph_pool_handle",
                                          "torch.cuda.make_graphed_callables",
                                          "torch.cuda.is_current_stream_capturing"):
            self.generic_visit(node)
            node.func = self.helper_call(node.func, "graph_constructor",
                                         [node.func, ast.Constant(name.rsplit(".", 1)[1])])
            self.note(node, "adapter", name + (" via guarded export" if name.endswith("make_graphed_callables") else " via native MPSGraph"))
            return node
        if self.compiler and re.fullmatch(r'torch\.cuda\.(?:Float|Half|BFloat16|Long|Int|Short|Byte|Char|Bool)Tensor',name):
            self.generic_visit(node)
            node.func=self.helper_call(node.func,'typed_constructor',[node.func,ast.Constant(name.split('.')[-1])])
            self.note(node,'adapter',name)
            return node
        if self.cupy and self.compiler:
            from .cupy_plan import resident_call
            rewritten=resident_call(self,node)
            if rewritten is not None:
                return rewritten
        # Only a direct copy into an existing module may skip transient device placement.
        # Preserve the bound method, evaluation order and the original loader identity.
        if (isinstance(node.func,ast.Attribute) and node.func.attr=="load_state_dict"
                and len(node.args)==1 and not node.keywords):
            call=node.args[0]
            key=ast.Constant(None)
            if (isinstance(call,ast.Subscript) and isinstance(call.slice,ast.Constant)
                    and type(call.slice.value) is str):
                key=call.slice
                call=call.value
            if (isinstance(call,ast.Call) and self.qualified(call.func)=="torch.load"
                    and len(call.args)==1 and not isinstance(call.args[0],ast.Starred)
                    and not call.keywords):
                self.note(call,"runtime","torch.load")
                return self.helper_call(node,"load_into",[self.visit(node.func),self.visit(call.func),
                                                         self.visit(call.args[0]),key])
        self.generic_visit(node)
        if self.compiler and name in {
            "torch.cuda.set_device","torch.distributed.is_initialized","torch.distributed.init_process_group",
            "torch.distributed.get_rank","torch.distributed.get_world_size","torch.distributed.all_reduce",
            "torch.sparse.mm","torch.sparse.sum","torch.sparse_coo_tensor"}:
            node.func=self.helper_call(node.func,'compiler_adapter',[node.func])
            self.note(node,'adapter',name)
            return node
        if self.cupy and name=='torch.from_dlpack' and len(node.args)==1 and not node.keywords:
            call=node.args[0]
            if isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr=='toDlpack' and not call.args and not call.keywords:
                return self.helper_call(node,'local_dlpack',[node.func,call.func.value])
        exports=_aten_exports.get()
        if node in self.registrations:
            self.note(node,"review","Validate the ATen declaration and CUDA unit at load time")
            node.func=self.helper_call(node.func,"registration_loader",[node.func])
            return node
        local_op=(self.registrations and re.fullmatch(r"torch\.ops\.[a-zA-Z]\w*\.[a-zA-Z]\w*",name)
                  and name.split('.')[2] not in ('aten','prim','prims','quantized','torchvision','mps','cuda'))
        if (local_op or (exports and name in exports)) and isinstance(node.func,ast.Attribute):
            namespace,method=name.split('.')[-2:]
            node.func=self.helper_call(node.func,"aten_operator",
                                       [node.func.value,ast.Constant(namespace),ast.Constant(method)])
            self.note(node,"runtime","Checked local implementation for "+name)
            return node
        if (name in ("torch.ops._C.paged_attention_v1", "torch.ops._C.paged_attention_v2",
                     "torch.ops._C_cache_ops.reshape_and_cache",
                     "torch.ops._C_cache_ops.reshape_and_cache_flash") and isinstance(node.func,ast.Attribute)):
            self.note(node, "runtime", "Check paged KV operator " + name)
            namespace,method=name.split('.')[-2:]
            node.func=self.helper_call(node.func,"paged_operator",
                                       [node.func.value,ast.Constant(namespace),ast.Constant(method)])
            return node
        if (name == "torch.ops.aten.grid_sampler_2d_backward" and not node.keywords
                and len(node.args) == 7 and not any(isinstance(a, ast.Starred) for a in node.args)):
            self.note(node, "runtime", "Check input and coordinate grid gradients")
            return self.helper_call(node, "grid_backward", [node.func, *node.args])
        if name in {"torchvision.utils.save_image", "torchvision.utils.make_grid"} and any(
                k.arg == "range" for k in node.keywords):
            self.note(node, "runtime", "Check legacy torchvision image range keyword")
            node.func = self.helper_call(node.func, "image_range", [node.func])
        elif name in ("torch.utils.cpp_extension.load", "torch.utils.cpp_extension.load_inline"):
            self.note(node, "review", "Only reviewed CUDA source pairs can load without compilation")
            node.func = self.helper_call(node.func, "load_extension", [node.func])
        elif name == "torch.topk" and os.getenv("METALPORT_STABLE_TOPK") == "1":
            self.note(node, "runtime", "Use index order for top-k ties")
            node.func = self.helper_call(node.func, "stable_topk", [node.func])
        elif name in _RUNTIME:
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
        if isinstance(node.func,ast.Attribute) and node.func.attr=="record_stream":
            self.note(node,"runtime","Check default queue tensor lifetime")
            wrapped=self.helper_call(node,"record_stream",[node.func,*node.args])
            wrapped.keywords=node.keywords
            return wrapped
        if isinstance(node.func, ast.Attribute) and node.func.attr == "cuda":
            wrapped = self.helper_call(node, "place", [node.func, *node.args])
            wrapped.keywords = node.keywords
            return wrapped
        if self.placement == "source" and name not in _RUNTIME:
            direct = name == "torch.device" or (
                isinstance(node.func, ast.Attribute) and (node.func.attr in ("to","pin_memory","is_pinned") or
                    (node.func.attr == "type" and bool(node.args or node.keywords))))
            if direct or any(k.arg in ("device", "pin_memory", None) for k in node.keywords):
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


def transform(path, project=None, *, placement="dynamic", package_root=None):
    with tokenize.open(path) as stream:
        source = stream.read()
    # This complete operator module exposes three public functions. Its JIT
    # internals and vendor autotuner are not portable host APIs.
    if ("fp8_gemm_kernel" in source and
            fingerprint(source) == "9ad3f507578a620c7f4f2a2fd66de84b61c7ca989659c81d9c65e72c5355bad4"):
        code = compile("from metalport.fp8 import act_quant, weight_dequant, fp8_gemm",
                       str(path), "exec", dont_inherit=True)
        return code, [dict(line=1, kind="adapter", action="Triton -> block-scaled E4M3FN inference")]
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
    root = package_root or project
    if root is not None:
        for stmt in ast.walk(tree):
            if not isinstance(stmt,ast.Import):
                continue
            for item in stmt.names:
                target = packaged(item.name,root)
                if (target and item.name not in sys.modules and
                        PathFinder.find_spec(item.name,[str(path.parent),str(root),*sys.path]) is None):
                    plan.note(stmt,"adapter",f"Verified packaged extension {item.name} -> {target}")
                    item.asname = item.asname or item.name
                    item.name = target
    from ._compiler_state import enabled
    if enabled():
        if root is not None:
            from .compiler.project import route
            route(tree,plan,path,Path(root).resolve())
        for stmt in tree.body:
            if (isinstance(stmt, ast.ImportFrom) and not stmt.level
                    and stmt.module=="torch.nn.attention.flex_attention"
                    and all(n.name in ("flex_attention","create_block_mask") for n in stmt.names)):
                stmt.module="metalport.compiler.attention"
                plan.note(stmt, "adapter", "FlexAttention via FX and Metal")
    if "cupy" in source:
        cupy_plan.route(tree, plan)
    if enabled() and ("data_ptr" in source or "is_cuda" in source):
        from .compiler import cupy_helpers
        direct = any(isinstance(n,ast.Import) and any(a.name=="cupy" for a in n.names) for n in tree.body)
        if root and not plan.cupy and not direct:
            cupy_helpers.local_bridge(tree,root,path,plan)
        if "is_cuda" in source and ".cuda(" in source:
            cupy_helpers.placement_flags(tree,plan)
    if "triton" in source:
        if enabled():
            from .compiler import session as compiler_session
        if not enabled() or not compiler_session.route(tree, plan, path):
            vector_plan.route(tree, plan)
    if 'CUDAGraph' in source and not plan.native_graph:
        from . import eager
        eager.route(tree, plan)
    # This reviewed graph dispatcher has a complete eager branch. Its two
    # timing events have no consumers when enable_timing is false. Do not
    # infer these properties from a flag or method name in unknown programs.
    if ("update_graph_cache" in source and "torch.cuda.CUDAGraph" in source and
            fingerprint(source) in {"4e61268d100318cf4d5c9fb57b1a1af088df6b2a95a81bdd4ca4d1e69788a36c",
                                    "2b7c3bc7d24863454ff2f2f5ef6db7f7bc0e97de350872f8c2b16c076e966092"}):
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
        code, events = transform(Path(self.path), placement=self.active.placement, package_root=self.active.root)
        if getattr(self.active, "training", False):
            self.active.validate(events)
        if events:
            self.active.files[str(Path(self.path).relative_to(self.active.root))] = events
        return code


class ProjectFinder:
    def __init__(self, root, active):
        self.root, self.active = root, active
        self.hf=None

    def find_spec(self, fullname, path=None, target=None):
        from .placement import _active
        if _active.get() is not self.active or fullname.split(".")[0] in {"metalport", "torch"}:
            return None
        spec = PathFinder.find_spec(fullname, path)
        if spec is None and self.hf and target is None and path is None:
            from .compiler.project import package_spec,missing_module
            for entry in dict.fromkeys([str(self.root),*(s for s in sys.path if type(s) is str)]):
                directory=Path(entry).absolute()
                if directory.is_relative_to(self.root) and directory.resolve()==directory:
                    spec=package_spec(directory,fullname)
                    if spec is None and fullname.isidentifier() and fullname not in sys.stdlib_module_names:
                        spec=missing_module(fullname,[str(directory)],self.active,self.stack)
                        if spec:
                            return spec
                    if spec:
                        break
        if (spec is None or spec.loader is None) and self.hf and target is None and path:
            from .compiler.project import missing_module
            found=missing_module(fullname,path,self.active,self.stack)
            if found:return found
        if not spec or not isinstance(spec.loader, SourceFileLoader):
            return None
        if self.hf and fullname==self.hf.MODULE:
            spec.loader=self.hf.Loader(fullname,spec.origin)
            spec.loader.stack=self.stack
            return spec
        origin = Path(spec.origin).resolve()
        if not origin.is_relative_to(self.root):
            return None
        if _IGNORE.intersection(origin.relative_to(self.root).parts):
            return None
        spec.loader = LocalSource(fullname, origin, self.active)
        if self.hf and target is None:
            # Python wrappers can retain a closed extension through globals.
            # Evict only local modules loaded by this finder, and only when
            # this session compiled a package extension.
            self.stack.callback(self._release,fullname,spec.loader)
        return spec

    def _release(self,name,loader):
        if not getattr(self.active,"_declared_extensions",None):
            return
        module=sys.modules.get(name)
        if module is not None and vars(module).get("__loader__") is loader:
            sys.modules.pop(name)
            parent,_,leaf=name.rpartition(".")
            pkg=sys.modules.get(parent)
            if pkg and vars(pkg).get(leaf) is module:
                delattr(pkg,leaf)


@contextmanager
def local_sources(root, active):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    active.root = root
    finder = ProjectFinder(root, active)
    from ._compiler_state import enabled
    from contextlib import ExitStack
    with ExitStack() as stack:
        if enabled() and active.device=='mps':
            from .compiler import hf_backend
            finder.hf=hf_backend
            finder.stack=stack
            if hf_backend.MODULE in sys.modules:
                hf_backend.attach(stack,sys.modules[hf_backend.MODULE])
        sys.meta_path.insert(sys.meta_path.index(PathFinder), finder)
        stack.callback(sys.meta_path.remove,finder)
        yield


def run_script(path, arguments, device="mps", root=None, *, placement="dynamic", tune_metal=False,
               exact_fp32_inputs=False, native_streams=False, pack_linear=False):
    """Execute one trusted entry point with normal script arguments and __file__."""
    from . import enable
    entry = Path(path).resolve(strict=True)
    root = Path(root).resolve(strict=True) if root else entry.parent
    if not entry.is_file() or entry.suffix != ".py" or not entry.is_relative_to(root):
        raise ValueError("Choose a .py entry point inside the project root")
    with enable(device, root=root, placement=placement, tune_metal=tune_metal,
                exact_fp32_inputs=exact_fp32_inputs, native_streams=native_streams, pack_linear=pack_linear) as active:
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
