"""Run one pinned upstream project in a fresh process. Use from the checkout."""

from pathlib import Path
import hashlib
import json
import os
import sys
import time
import traceback
import torch
import metalport
from metalport.compiler import use_compiler

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CACHE = ROOT / ".cache/transfer1"
LOCK = HERE / ("extra.json" if sys.argv[1:2] == ["smollm"] else "lock.json")
PLAN = json.loads(LOCK.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(name):
    for path, file in PLAN["files"].items():
        if path.startswith(name + "/"):
            if sha((CACHE / "project" / path).read_bytes()) != file["sha256"]:
                raise ValueError("Changed upstream source " + path)


def build(name, cfg):
    if name == "rwkv":
        os.environ.update(RWKV_FLOAT_MODE="fp32", RWKV_LOAD_MODEL="True")
        from src.model import GPT, GPTConfig

        return GPT(GPTConfig(**cfg))
    if name == "ladder":
        from gpt_fast.gpt_ladder_TP import GPTLadder, ModelArgs

        return GPTLadder(ModelArgs(**cfg))
    if name == "ssn":
        from models.superpixel_models.ssn import SSN

        return SSN(**cfg)
    if name == "nat":
        from NAT_cuda import NAT

        return NAT(**cfg)
    if name in ("pythia", "smollm"):
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM.from_pretrained(".", local_files_only=True, **cfg)
    raise ValueError(name)


def batch(name, n, seed):
    rng = torch.Generator().manual_seed(seed + n)
    if name == "ssn":
        return (torch.randn(n, 3, 32, 32, generator=rng),)
    if name == "nat":
        return (torch.randn(1, 3, n, n, generator=rng),)
    tokens = torch.randint(0, 257, (1, n), generator=rng)
    if name == "rwkv":
        return tokens, tokens.roll(-1, 1)
    if name == "ladder":
        return tokens, torch.arange(n)
    return (torch.randint(0, 48000, (1, n), generator=rng),)


def invoke(name, model, args):
    if name in ("pythia", "smollm"):
        return [model(*args, use_cache=False).logits]
    if name == "ssn":
        result = model(*args)
        return [result["assoc_map"], result["sp_indices"]]
    if name == "rwkv":
        logits = []
        hook = model.head.register_forward_hook(lambda m, a, y: logits.append(y))
        try:
            loss = model(*args)
        finally:
            hook.remove()
        return [logits[0], loss]
    return [model(*args)]


@torch.inference_mode()
def main(name, tag, precision="requested"):
    if precision not in ("requested", "fp32"):
        raise ValueError(precision)
    verify(name)
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0" or not torch.backends.mps.is_available():
        raise RuntimeError("Requires MPS with automatic fallback disabled")
    out = ROOT / "outputs/transfer1" / tag
    out.mkdir(exist_ok=True, parents=True)
    base = CACHE / "project" / name
    os.chdir(base)
    sys.path.insert(0, str(base))
    torch.set_num_threads(1)
    torch.manual_seed(PLAN["seed"])
    case = PLAN["models"][name]
    pkg = Path(metalport.__file__).parent
    runtime = sha(
        "".join(
            str(p.relative_to(pkg)) + sha(p.read_bytes())
            for p in sorted(pkg.rglob("*"))
            if p.suffix in (".py", ".metal")
        ).encode()
    )
    info = dict(
        name=name,
        area=case["area"],
        runtime=runtime,
        lock=sha(LOCK.read_bytes()),
        rows=[],
        completed=False,
    )
    state = None
    try:
        options = {"transformers_fp32": True} if precision == "fp32" else {}
        with (
            use_compiler(
                **options,
                triton_command=[sys.executable, str(ROOT / "validation/round123/offline.py")],
            ),
            metalport.enable("mps", root=base) as state,
        ):
            model = build(name, case["config"]).eval().cuda()
            info["dtype"] = str(next(model.parameters()).dtype)
            info["parameters"] = sum(p.numel() for p in model.parameters())
            assert all(p.is_mps for p in model.parameters())
            if name == "ladder":
                with torch.device("cuda"):
                    model.setup_caches(1, 64)
            params = (
                {k: v.cpu() for k, v in model.state_dict().items()}
                if name not in ("pythia", "smollm")
                else {}
            )
            for n in case["inputs"]:
                host = batch(name, n, PLAN["seed"])
                args = tuple(a.cuda() for a in host)
                torch.mps.synchronize()
                before = state.counts.copy()
                start = time.perf_counter()
                outputs = invoke(name, model, args)
                torch.mps.synchronize()
                duration = time.perf_counter() - start
                calls = state.counts - before
                assert all(t.is_mps and t.numel() and t.isfinite().all().item() for t in outputs)
                actual = [t.cpu() for t in outputs]
                row = dict(
                    n=n,
                    calls=dict(calls),
                    ms=duration * 1000,
                    shapes=[list(t.shape) for t in actual],
                )
                info["rows"].append(row)
                torch.save(dict(inputs=host, outputs=actual), out / f"{name}-{n}.pt")
            torch.save(params, out / f"{name}.pt")
            info["completed"] = True
    except Exception as exc:
        info["failure"] = type(exc).__name__ + ": " + str(exc)[:500]
        traceback.print_exc()
    finally:
        if state:
            info["calls"] = dict(state.counts)
        verify(name)
        (out / f"{name}.json").write_text(json.dumps(info, indent=2) + "\n")
        print(name, info.get("failure", "ran")[:190], info.get("calls", {}), flush=True)
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    if not info["completed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main(*sys.argv[1:])
