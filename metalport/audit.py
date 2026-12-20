"""Source-only audit. Changes are always proposals, never automatic writes."""
import ast
import difflib
from pathlib import Path
import re

_FLASH = {"flash_attn_func", "flash_attn_qkvpacked_func", "flash_attn_kvpacked_func",
          "flash_attn_varlen_func", "flash_attn_varlen_qkvpacked_func",
          "flash_attn_varlen_kvpacked_func", "flash_attn_with_kvcache"}

_X_BIASES = {"LowerTriangularMask", "LowerTriangularFromBottomRightMask",
             "LowerTriangularFromBottomRightLocalAttentionMask", "BlockDiagonalMask",
             "BlockDiagonalCausalMask", "BlockDiagonalCausalFromBottomRightMask",
             "BlockDiagonalPaddedKeysMask", "BlockDiagonalCausalWithOffsetPaddedKeysMask"}

ROUTES = {
    "causal_conv1d": ("metalport.causal_conv", {"causal_conv1d_fn", "causal_conv1d_update"}),
    "causal_conv1d.causal_conv1d_interface": ("metalport.causal_conv", {"causal_conv1d_fn", "causal_conv1d_update"}),
    "causal_conv1d.causal_conv1d_varlen": ("metalport.causal_conv", {"causal_conv1d_varlen_states"}),
    "flashinfer": ("metalport.infer_attention", {"segment_packbits", "BatchPrefillWithPagedKVCacheWrapper", "BatchDecodeWithPagedKVCacheWrapper", "single_prefill_with_kv_cache", "single_decode_with_kv_cache", "merge_state", "merge_states", "merge_state_in_place"}),
    "flashinfer.cascade": ("metalport.infer_attention", {"merge_state", "merge_states", "merge_state_in_place"}),
    "flashinfer.quantization": ("metalport.infer_attention", {"packbits", "segment_packbits"}),
    "flashinfer.prefill": ("metalport.infer_attention", {"BatchPrefillWithPagedKVCacheWrapper", "single_prefill_with_kv_cache"}),
    "flashinfer.decode": ("metalport.infer_attention", {"BatchDecodeWithPagedKVCacheWrapper", "single_decode_with_kv_cache"}),
    "diff_gaussian_rasterization": ("metalport.raster", {"GaussianRasterizationSettings", "GaussianRasterizer"}),
    "torch_scatter": ("metalport.indexed", {"scatter", "scatter_add", "scatter_sum", "scatter_mean", "segment_coo"}),
    "bitsandbytes.functional": ("metalport.quantized", {"QuantState", "dequantize_4bit", "int8_vectorwise_dequant"}),
    "xformers.ops": ("metalport.xops", _X_BIASES | {"memory_efficient_attention", "unbind", "fmha"}),
    "xformers.ops.fmha": ("metalport.xops", _X_BIASES | {"memory_efficient_attention", "attn_bias"}),
    "xformers.ops.fmha.attn_bias": ("metalport.xops", _X_BIASES),
    "mmcv.ops": ("metalport.deform", {"modulated_deform_conv2d", "ModulatedDeformConv2d",
        "ModulatedDeformConv2dPack", "deform_conv2d", "DeformConv2d", "DeformConv2dPack",
        "roi_align", "RoIAlign", "nms", "batched_nms"}),
    "flash_attn": ("metalport.attention", _FLASH),
    "flash_attn.layers.rotary": ("metalport.flash_rotary", {"RotaryEmbedding"}),
    "flash_attn.flash_attn_interface": ("metalport.attention", _FLASH),
    "mamba_ssm.ops.selective_scan_interface": ("metalport.scan", {"selective_scan_fn", "selective_scan_ref", "mamba_inner_fn"}),
    "mamba_ssm.ops.triton.ssd_combined": ("metalport.ssd", {"mamba_chunk_scan_combined", "mamba_split_conv1d_scan_combined"}),
    "mamba_ssm.ops.triton.layernorm_gated": ("metalport.ssd", {"RMSNorm", "LayerNorm"}),
    "mamba_ssm.ops.triton.layer_norm": ("metalport.ssm_v2", {"RMSNorm", "layer_norm_fn", "rms_norm_fn"}),
    "mamba_ssm.ops.triton.layernorm": ("metalport.ssm", {"RMSNorm", "layer_norm_fn", "rms_norm_fn"}),
    "mamba_ssm.ops.triton.selective_state_update": ("metalport.ssm", {"selective_state_update"}),
}
REVIEW = {
    "flashinfer": "Check attention layout, masking and paged cache options",
    "diff_gaussian_rasterization": "Review metalport.gaussian.rasterize, camera, SH and gradient semantics",
    "gsplat": "Check metalport.gaussian.rasterize projection and compositing options",
    "warpconvnet": "Review sparse support and spatial kernel order before using metalport.sparse",
    "MinkowskiEngine": "Check metalport.sparse, coordinate order, kernel layout and transpose support",
    "torchmcubes": "Check metalport.cubes.marching_cubes and review axis order, normals, and index dtype",
    "kaolin": "Check native 3D operators and surface conventions",
    "pytorch3d.ops": "Check compiled geometry operators and device support",
    "triton": "Review Triton kernel and launch semantics",
    "xformers": "Inspect masks, attention bias and layout before SDPA",
    "flash_attn": "Check FlashAttention signature and variable-length support",
    "mamba_ssm": "Check scan grouping, gates and state return",
    "bitsandbytes": "Verify quantization format and weight loading",
    "cupy": "Replace CUDA arrays and raw kernels",
    "mmcv.ops": "Check compiled operator support, including deformable offsets",
    "torch.utils.cpp_extension": "Inspect native extension build and dependencies",
    "torch.cuda": "Review CUDA runtime call or device guard",
    "torch.distributed": "Review communication backend and single-device path",
    "apex": "Review fused operations and mixed precision",
    "nvdiffrast": "Requires rasterizer alternative",
    "spconv": "Requires sparse convolution alternative",
    "causal_conv1d": "Verify grouped convolution and padding",
    "selective_scan_cuda": "Compiled CUDA binding needs replacement",
    "torch.backends.cuda": "Review backend flags",
    "torch.backends.cudnn": "Review cuDNN settings",
    "cuda": "Review CUDA bindings",
}
IGNORE = {".git", ".venv", "venv", "__pycache__", ".cache", "node_modules", "build", "dist"}


def optional_xformers(tree):
    """Keep a project's optional import and native fallback available by default."""
    return {node for guard in ast.walk(tree) if isinstance(guard, ast.Try)
            and any(h.type is None or any(isinstance(t, ast.Name) and
                    t.id in {"ImportError","ModuleNotFoundError","Exception","BaseException"}
                    for t in ast.walk(h.type)) for h in guard.handlers)
            for stmt in guard.body for node in ast.walk(stmt)
            if (isinstance(node, ast.ImportFrom) and (node.module or "").startswith("xformers.")
                or isinstance(node, ast.Import) and any(a.name.startswith("xformers.") for a in node.names))}


def reason(name):
    for prefix, message in REVIEW.items():
        if name == prefix or name.startswith(prefix + "."):
            return message


def inspect_source(source, filename="model.py"):
    """Use byte offsets because AST columns count UTF-8 bytes."""
    findings, edits = [], []
    try:
        tree = ast.parse(source, filename)
    except SyntaxError as err:
        return [{"file": filename, "line": err.lineno, "kind": "parse", "action": err.msg}], source
    data = source.encode()
    starts = [0]
    for line in data.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))

    def report(node, kind, action, replacement=None):
        findings.append(dict(file=filename, line=node.lineno, kind=kind, action=action))
        if replacement is not None:
            start = starts[node.lineno-1] + node.col_offset
            end = starts[node.end_lineno-1] + node.end_col_offset
            edits.append((start, end, replacement.encode()))

    optional = optional_xformers(tree)
    aliases = {}
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                aliases[item.asname or item.name.split(".")[0]] = item.name if item.asname else item.name.split(".")[0]
                if msg := reason(item.name):
                    report(node, "review", msg)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            module = node.module
            for item in node.names:
                aliases[item.asname or item.name] = module + "." + item.name
            if module in ROUTES and node not in optional:
                target, names = ROUTES[module]
                if all(item.name in names for item in node.names) and node.lineno == node.end_lineno:
                    text = ast.get_source_segment(source, node)
                    report(node, "adapter", f"Check {target} capability limits", text.replace(module, target, 1))
                    continue
            if msg := reason(module) or next((reason(module+"."+i.name) for i in node.names
                                              if reason(module+"."+i.name)), None):
                report(node, "review", msg)

    def qualified(node):
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return qualified(node.value) + "." + node.attr
        return ""

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            parent = parents.get(node)
            if isinstance(parent, ast.Attribute) and parent.value is node:
                continue
            name = qualified(node)
            if name.startswith(("torch.cuda.", "torch.backends.cuda.", "torch.backends.cudnn.",
                                "torch.distributed.", "torch.utils.cpp_extension.")):
                report(node, "review", f"Review runtime dependency {name}")
            elif node.attr == "is_cuda":
                report(node, "review", "Review device-specific branch")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "cuda":
            text = ast.get_source_segment(source, node)
            if not node.args and not node.keywords and text.endswith(".cuda()"):
                # Replace only the suffix so nested calls and non-ASCII source retain offsets.
                report(node, "device", "Verify receiver is a Tensor or Module and target is MPS")
                end = starts[node.end_lineno-1] + node.end_col_offset
                edits.append((end-7, end, b'.to("mps")'))
            else:
                report(node, "review", "Review CUDA device index and transfer options")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if not re.fullmatch("cuda(:[0-9]+)?|nccl", node.value):
                continue
            parent = parents.get(node)
            if isinstance(parent, ast.JoinedStr):
                report(node, "review", "Dynamic CUDA device string")
                continue
            direct = (isinstance(parent, ast.keyword) and parent.arg in {"device", "map_location"}
                      or isinstance(parent, ast.Call) and parent.args and parent.args[0] is node
                      and (qualified(parent.func) == "torch.device"
                           or isinstance(parent.func, ast.Attribute) and parent.func.attr == "to"))
            if direct and node.value in {"cuda", "cuda:0"}:
                report(node, "device", "Verify single-device placement", '"mps"')
            else:
                report(node, "review", f"Review literal {node.value!r}")
    for start, end, replacement in sorted(edits, reverse=True):
        data = data[:start] + replacement + data[end:]
    rewritten = data.decode()
    if edits:
        ast.parse(rewritten, filename)
    return sorted(findings, key=lambda f: f["line"]), rewritten


def audit(root):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    files = sorted(root.rglob("*")) if root.is_dir() else [root]
    findings, patches, checked = [], [], 0
    for path in files:
        name = path.relative_to(root) if root.is_dir() else Path(path.name)
        if IGNORE.intersection(name.parts) or path.is_symlink() or not path.is_file():
            continue
        if path.suffix.lower() in {".cu", ".cuh", ".ptx", ".cubin", ".fatbin"}:
            findings.append(dict(file=str(name), line=1, kind="native", action="Inspect CUDA source or binary"))
            checked += 1
            continue
        if path.suffix != ".py":
            continue
        checked += 1
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as err:
            findings.append(dict(file=str(name), line=1, kind="parse", action=str(err)))
            continue
        rows, changed = inspect_source(source, str(name))
        findings.extend(rows)
        if source != changed:
            def lines(s):
                return (s if s.endswith("\n") else s+"\n").splitlines(True)
            patches.extend(difflib.unified_diff(lines(source), lines(changed), f"a/{name}", f"b/{name}"))
    return dict(files_checked=checked, findings=findings), "".join(patches)
