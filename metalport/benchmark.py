"""Reproducible, local inference timings. Only allowlisted metadata leaves the timer."""

from contextlib import nullcontext
import hashlib
from importlib.metadata import PackageNotFoundError, distribution, version
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tomllib
from time import perf_counter_ns
import uuid

SUITE = "metalport-community-v1"
SEED = 108
WARMUPS = 5
TRIALS = 21


def arguments(cmd):
    cmd.add_argument(
        "--device",
        choices=("auto", "mps", "cuda", "cpu"),
        default="auto",
        help="Prefer Apple GPU, then native CUDA. CPU must be requested explicitly.",
    )
    cmd.add_argument("--output", type=Path, help="Save JSON and a Markdown summary alongside it")
    cmd.add_argument(
        "--validate-hardware", action="store_true",
        help="Include grouped attention, local Apple GPU probes and kernel decisions",
    )
    cmd.add_argument(
        "--decode",
        action="store_true",
        help="Also measure FP16 grouped-query attention on MPS without model downloads",
    )
    cmd.add_argument(
        "--fastwan",
        action="store_true",
        help="Also generate a fixed 480p clip using the local FastWan checkout and weights",
    )


def hardware(torch, device):
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cuda"
    if device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError(
                "MPS is unavailable. Use a native Apple silicon Python and MPS build."
            )
        name = torch.backends.mps.get_name()
        cores = torch.backends.mps.get_core_count()
        memory = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], text=True))
        return dict(
            device=device, chip=name, gpu_cores=cores, unified_memory_gib=round(memory / 2**30)
        )
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("No usable GPU. Pass --device cpu for an explicit CPU reference.")
        gpu = torch.cuda.get_device_properties(0)
        return dict(
            device=device,
            chip=gpu.name,
            vram_gib=round(gpu.total_memory / 2**30, 1),
            cuda=torch.version.cuda,
        )
    return dict(device="cpu", chip=platform.machine())


def _runtime_version(root):
    """A checkout can shadow a different installed distribution."""
    try:
        project = tomllib.loads((root.parent / "pyproject.toml").read_text("utf-8"))["project"]
        if (project["name"] == "metalport" and isinstance(project["version"], str)
                and project["version"].strip()):
            return project["version"]
    except (OSError, KeyError, TypeError, ValueError):
        pass
    try:
        dist = distribution("metalport")
        if Path(dist.locate_file("metalport")).resolve() == root:
            return dist.version
    except (PackageNotFoundError, OSError):
        pass
    return "source"


def runtime_info(torch):
    root = Path(__file__).resolve().parent
    release = _runtime_version(root)
    digest = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.suffix in (".py", ".metal", ".cu", ".mm"):
            digest.update(p.relative_to(root).as_posix().encode())
            digest.update(hashlib.sha256(p.read_bytes()).digest())
    return dict(
        metalport=release,
        runtime_sha256=digest.hexdigest(),
        os="macOS" if platform.system() == "Darwin" else platform.system(),
        os_version=platform.mac_ver()[0] or platform.release(),
        python=platform.python_version(),
        torch=str(torch.__version__),
    )


def measure(run, sync):
    for _ in range(WARMUPS):
        result = run()
    sync()
    times = []
    for _ in range(TRIALS):
        start = perf_counter_ns()
        result = run()
        sync()
        times.append((perf_counter_ns() - start) / 1e6)
    if not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError("Invalid timing")
    return result, dict(
        median_ms=statistics.median(times),
        p90_ms=sorted(times)[math.ceil(0.90 * TRIALS) - 1],
        samples_ms=times,
    )


def workloads(torch):
    """Fixed inputs originate on CPU. All three workloads use the same FP32 recipe."""
    from torch.nn import functional as F
    from .attention import flash_attn_func

    rand = torch.Generator(device="cpu").manual_seed(SEED)

    def draw(*shape):
        return torch.randn(*shape, device="cpu", dtype=torch.float32, generator=rand)

    # Pass each input and its device-independent computation to the timing loop.
    def conv(x, w):
        for _ in range(4):
            x = F.relu(F.conv2d(x, w, padding=1) + x)
        return x

    def mlp(x, w, u):
        return F.gelu(x @ w, approximate="tanh") @ u

    def sdpa(q, k, v):
        return (
            F.scaled_dot_product_attention(*(t.transpose(1, 2) for t in (q, k, v)))
            .transpose(1, 2)
            .contiguous()
        )

    yield (
        "Vision · residual convolutions",
        conv,
        conv,
        (draw(1, 64, 128, 128), draw(64, 64, 3, 3) / 32),
    )
    yield (
        "Transformer · feed-forward",
        mlp,
        mlp,
        (draw(512, 1536), draw(1536, 4096) / 40, draw(4096, 1536) / 64),
    )
    yield (
        "Dense attention · 1024 tokens",
        sdpa,
        flash_attn_func,
        tuple(draw(1, 1024, 8, 64) for _ in range(3)),
    )


def run_cases(torch, device):
    from . import enable

    sync = {"mps": torch.mps.synchronize, "cuda": torch.cuda.synchronize, "cpu": lambda: None}[
        device
    ]
    cases = []
    for name, reference, adapted, host in workloads(torch):
        gold = reference(*host)
        record = dict(name=name, shapes=[list(x.shape) for x in host], timings={})
        for route in ["native", "metalport"] if device == "mps" else ["native"]:
            active = route == "metalport"
            with enable("mps") if active else nullcontext():
                data = tuple(x.cuda() if active else x.to(device) for x in host)
                if any(x.device.type != device for x in data):
                    raise RuntimeError("Unexpected input placement")
                fn = adapted if active else reference
                output, timing = measure(lambda: fn(*data), sync)
            if (
                output.device.type != device
                or output.dtype != gold.dtype
                or output.shape != gold.shape
            ):
                raise ValueError(f"{name} returned an unexpected output")
            actual = output.cpu()
            error = float((actual - gold).norm() / gold.norm().clamp_min(1e-9))
            if not math.isfinite(error) or error > 1e-3:
                raise ValueError(f"{name} failed CPU verification, relative L2 {error}")
            record["timings"][route] = {**timing, "relative_l2": error}
        cases.append(record)
    return cases


def decode_cases(torch):
    """Time identical grouped SDPA calls, then check every output against CPU FP64."""
    from torch.nn import functional as F
    from . import enable

    rows = []
    for heads, groups, queries, length, width in (
        (16, 4, 1, 4096, 64),
        (16, 4, 4, 4096, 64),
        (32, 4, 1, 8192, 128),
    ):
        gen = torch.Generator(device="cpu").manual_seed(SEED)
        q = torch.randn(1, heads, queries, width, generator=gen, device="cpu").half()
        k, v = torch.randn(2, 1, groups, length, width, generator=gen, device="cpu").half()
        # Use the same suffix-aligned visibility on both paths. For one query
        # the explicit all-valid mask also avoids unstable native MPS reads.
        mask = torch.ones(queries, length, dtype=torch.bool, device="cpu").tril(length - queries)
        ref = F.scaled_dot_product_attention(
            q.double(),
            k.double().repeat_interleave(heads // groups, 1),
            v.double().repeat_interleave(heads // groups, 1),
            attn_mask=mask,
        )
        inputs = tuple(x.to("mps") for x in (q, k, v))
        visible = mask.to("mps")
        name = f"GQA · {queries} × {length} · {heads}/{groups} heads · dim {width}"
        row = dict(name=name, shapes=[list(t.shape) for t in inputs], timings={})
        for route in ("native", "metalport"):
            outputs = []

            def call():
                y = F.scaled_dot_product_attention(*inputs, attn_mask=visible, enable_gqa=True)
                outputs.append(y)
                return y

            with enable("mps") if route == "metalport" else nullcontext() as state:
                _, timing = measure(call, torch.mps.synchronize)
                if state is not None:
                    counts = {name: state.counts[f"attention/dense_gqa_{name}"]
                              for name in ("metal", "native")}
                    if sorted(counts.values()) != [0, WARMUPS + TRIALS]:
                        raise RuntimeError("Unexpected or changing decode path")
                    row["metalport_backend"] = max(counts, key=counts.get)
            if any(y.shape != q.shape or not y.is_mps or y.dtype != q.dtype for y in outputs):
                raise ValueError(f"{name} returned an unexpected output")
            results = torch.stack(outputs).cpu().double()
            errors = (results - ref).flatten(1).norm(dim=1) / ref.norm().clamp_min(1e-9)
            error = float(errors.max())
            if not math.isfinite(error) or error > 1e-3:
                raise ValueError(f"{name} {route} failed CPU verification, max relative L2 {error}")
            row["timings"][route] = {**timing, "relative_l2": error}
        rows.append(row)
    return rows


def fastwan():
    root = Path(__file__).resolve().parent.parent
    if root != Path.cwd().resolve() or not (root / "wan_trials.py").is_file():
        raise ValueError(
            "Use python -m metalport benchmark --fastwan from the trusted source checkout"
        )
    runner = root / "fastwan_long.py"
    assets = [
        "ports/fastwan/config.json",
        "ports/taew2_1.pth",
        "wan/text_encoder/model.safetensors",
        "ports/fastwan/diffusion_pytorch_model.safetensors",
        "wan/tokenizer/tokenizer_config.json",
    ]
    if not runner.is_file() or not all((root / ".cache" / item).is_file() for item in assets):
        raise ValueError(
            "Run --fastwan from a trusted MetalPort checkout after the model setup in RUNNERS.md"
        )
    name = "community-" + uuid.uuid4().hex
    (root / "outputs").mkdir(exist_ok=True)
    command = [
        sys.executable,
        str(runner),
        "--name",
        name,
        "--tiny",
        "--frames",
        "81",
        "--width",
        "832",
        "--height",
        "480",
        "--seed",
        str(SEED),
        "--fps",
        "16",
        "--no-join-queries",
        "--head-chunk",
        "1",
        "--rows",
        "8192",
        "--kv-stride",
        "1",
    ]
    subprocess.run(command, check=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    r = json.loads((root / "outputs" / f"{name}.json").read_bytes())
    settings = dict(
        width=832,
        height=480,
        frames=81,
        seed=SEED,
        steps=3,
        fps=16,
        decoder="taew2_1",
        head_chunk=1,
    )
    if (
        r["tokens"] != 32760
        or r["resumes"]
        or r["attention"] != "global dense"
        or r.get("prompt_cache_hit")
        or r["join_queries"]
        or r["encoded"]["frames"] != 81
        or any(r["settings"][key] != value for key, value in settings.items())
    ):
        raise ValueError("Unexpected FastWan settings")
    sources = [
        "fastwan_long.py",
        "wan_mlx.py",
        "wan_trials.py",
        "wan_video.py",
        "wan_tiny.py",
        "text_video.py",
    ]
    digest = hashlib.sha256(
        b"".join(hashlib.sha256((root / file).read_bytes()).digest() for file in sources)
    )
    return dict(
        model=r["model"],
        settings=settings,
        runner_sha256=digest.hexdigest(),
        video_sha256=r["encoded"]["sha256"],
        join_queries=r["join_queries"],
        prompt_sha256=hashlib.sha256(r["settings"]["prompt"].encode()).hexdigest(),
        recipe="fastwan-480p-81-dense-taehv-v1",
        mlx=r["mlx"],
        fused_rotary=r["fused_rotary"],
        total_s=r["total_seconds"],
        denoise_s=r["denoise_seconds"],
        stages_s={k: v["seconds"] for k, v in r["stages"].items()},
        peak_mlx_bytes=max(v["mlx_peak_bytes"] for v in r["stages"].values()),
    )


def markdown(result):
    h = result["hardware"]
    env = result["software"]
    label = h["chip"]
    if "gpu_cores" in h:
        label += f" · {h['gpu_cores']} GPU cores · {h['unified_memory_gib']} GiB"
    lines = [
        f"**{result['suite']} · {label}**",
        f"{h['device'].upper()} · {env['os']} {env['os_version']} · PyTorch {env['torch']} · MetalPort {env['metalport']} ({env['runtime_sha256'][:10]})",
        "",
    ]
    if "tiled_attention" in result:
        lines.extend([f"Tiled attention setting · {result['tiled_attention']}", ""])
    for key, label in (("cases", "FP32 synthetic inference"), ("decode", "FP16 grouped attention")):
        if key not in result:
            continue
        lines += [
            f"{label} · median ms over {result['repeats']} calls · lower is better",
            "",
            "| Workload | Native PyTorch | MetalPort |",
            "| --- | ---: | ---: |",
        ]
        for row in result[key]:
            cells = [
                f"{t['median_ms']:.3f}" if t else "—"
                for t in (row["timings"].get(k) for k in ("native", "metalport"))
            ]
            lines.append("| " + " | ".join([row["name"], *cells]) + " |")
        lines.append("")
    lines.pop()
    if "fastwan" in result:
        v = result["fastwan"]
        lines += [
            "",
            f"FastWan · 81 frames at 480p · {v['total_s']:.2f} s total · {v['denoise_s']:.2f} s denoising",
            f"MLX {v['mlx']} · fused rotary {v['fused_rotary']} · runner {v['runner_sha256'][:10]} · MP4 {v['video_sha256'][:10]}",
        ]
    if "validation" in result:
        checks = result["validation"]
        lines += ["", f"Device checks · {sum(v == 'pass' for v in checks.values())}/{len(checks)} passed"]
        lines.extend(f"- {k} · {v}" for k, v in checks.items() if v != "pass")
        lines += ["", "Local kernel decisions (warm probes)", ""]
        for trial in result["kernel_choices"]:
            family = trial["family"]
            if family == "gqa_backend":
                _, _, _, queries, _, _, length, _ = trial["signature"]
                family += f" ({queries} × {length})"
            line = f"- {family} · {trial['reference']} → {trial['selected']}"
            for name, reason in trial.get("rejected", {}).items():
                line += f" · {name} rejected ({reason})"
            lines.append(line)
    return "\n".join(lines) + "\n"


def run(args):
    import torch

    hardware_info = hardware(torch, args.device)
    device = hardware_info["device"]
    validate = getattr(args, "validate_hardware", False)
    if validate and device != "mps":
        raise ValueError("--validate-hardware requires MPS")
    if args.decode and device != "mps":
        raise ValueError("--decode requires MPS")
    if args.fastwan and device != "mps":
        raise ValueError("--fastwan requires MPS")
    if args.output:
        path = args.output
        if path.suffix.lower() != ".json":
            raise ValueError("Use a .json output filename")
        if path.exists() or path.with_suffix(".md").exists():
            raise ValueError("Choose a fresh report filename")
        path.parent.mkdir(exist_ok=True, parents=True)
    if device == "mps" and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise ValueError("Disable MPS fallback before benchmarking")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    result = dict(
        suite=SUITE,
        software=runtime_info(torch),
        hardware=hardware_info,
        precision="float32",
        seed=SEED,
        warmups=WARMUPS,
        repeats=TRIALS,
    )
    if device == "mps":
        policy = os.getenv("METALPORT_TILED_ATTENTION", "auto")
        result["tiled_attention"] = policy if policy in ("0", "1") else "auto"
    if args.fastwan:
        result["fastwan"] = fastwan()
    with torch.inference_mode():
        result["cases"] = run_cases(torch, device)
        if args.decode or validate:
            result["decode"] = decode_cases(torch)
        if device == "mps":
            from . import autotune
            result["autotune"] = autotune.enabled()
            if validate:
                from .hardware import validate as check_device
                result["validation"] = check_device()
                try:
                    result["software"]["mlx"] = version("mlx")
                except PackageNotFoundError:
                    pass
            result["kernel_choices"] = autotune.reports()
    summary = markdown(result)
    if args.output:
        with path.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
        with path.with_suffix(".md").open("x", encoding="utf-8") as f:
            f.write(summary)
    print(summary)
