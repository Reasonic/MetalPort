"""Compare resident and layer-streamed generation on upstream CUDA Mamba models."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from contextlib import ExitStack, nullcontext
from pathlib import Path

import torch

import metalport
from metalport.causal_conv import raw_prefill_history
from metalport.compiler import use_compiler
from metalport.rank_stream import stream_groups
from validation.round28.run import LOCK, REV, SRC

from .v3_ranges import digest, verify

MODELS = {
    "mamba2attn-2.7b": (
        "5e0f47f0003095d6bdda3ad6fd7f3f41f274accb",
        "29ef3d66029edda52de331e76e93fde8aa024b25546dc5daf2e8e0c2588cf800",
        "730142f91e21e6225291625c3f7cbe8fbd2ccc824bf567b13aadead4d2909354",
    ),
    "mamba-790m": (
        "557be521b8e2f9c53c00f552cee8b03adfa2e69b",
        "28243d7ad2c9488895ac513273872424d02f079f70ac6eb2381a969fea340b42",
        "2101e887b173fd431552d9d2cc8e2cc18f234648d504be851f1ccec50aaf0ae3",
    ),
    "mamba2-370m": (
        "0eb4c69a118dc9b7568ce0b52990dc8f99967983",
        "8578c7e2641ad9917128bb1a2d8d894cce9ff25eff345a681e2989be3b81af1f",
        "a8b7f4790e02abc88301118b8559014a2d47222582289c93eeeab034ee8ca15d",
    ),
    "mamba2-780m": (
        "2f1ce3195cbfbf0b2f0c01fdf8856b6dbe4ac10e",
        "bdcf4c6c1c33721726d769e04446981603183fea81738f9b38d71f398c87f41f",
        "a210e4df8109cde42c578c51576600e828b4a61205df16edeff300c308fa5680",
    ),
}
# GPT-NeoX token IDs for "The capital of Japan is", a Python addition
# function ending with an indented return, and "Hello".
PROMPTS = (
    (510, 5347, 273, 4047, 310),
    (1545, 823, 9, 66, 13, 270, 2262, 187, 50274, 2309),
    (12092,),
)


def retrieve(path, url, sha, limit):
    if path.exists():
        return  # The caller checks existing files before use.
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as d:
        tmp = Path(d) / "part"
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--max-filesize",
                str(limit),
                "--retry",
                "2",
                "-o",
                str(tmp),
                url,
            ],
            check=True,
        )
        verify(digest(tmp) == sha, "Wrong download digest")
        os.replace(tmp, path)


def verify_source(download=False):
    archive = SRC.parent / "mamba.tgz"
    if download:
        retrieve(
            archive,
            f"https://codeload.github.com/state-spaces/mamba/tar.gz/{REV}",
            LOCK["mamba.tgz"],
            100_000_000,
        )
    verify(digest(archive) == LOCK["mamba.tgz"], "Wrong source archive")
    expected = set()
    with tarfile.open(archive) as tar:
        for item in tar:
            rel = Path(*Path(item.name).parts[1:])
            if (
                item.isfile()
                and rel.parts
                and rel.parts[0] == "mamba_ssm"
                and rel.suffix == ".py"
            ):
                path = SRC / rel
                verify(
                    path.resolve().is_relative_to(SRC.resolve()),
                    "Unexpected source path",
                )
                expected.add(path)
                data = tar.extractfile(item).read()
                if download and not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as f:
                        f.write(data)
                verify(path.read_bytes() == data, "Unverified source")
    verify(
        expected and expected == set((SRC / "mamba_ssm").rglob("*.py")),
        "Unexpected source files",
    )


def attach(net, state, stack):
    verify(net.state_dict().keys() == state.keys(), "Unexpected unmapped state")

    def read(key):
        return state[key], None

    modules = [
        "backbone.embedding",
        *(f"backbone.layers.{i}" for i in range(len(net.backbone.layers))),
        "lm_head",
    ]
    stack.enter_context(stream_groups(net, modules, read))


def sequence(net, cache, prompt, steps, raw=False):
    x = torch.tensor([prompt], device="mps")
    state = cache(x.size(1) + steps, 1)
    outputs = []
    for j in range(steps):
        scope = nullcontext()
        if j == 0 and raw:
            bindings = []
            for i in net.config.attn_layer_idx:
                block = net.backbone.layers[i].mixer
                verify(block.mlp_dim == 0, "Unexpected projection layout")
                bindings.append(
                    (
                        block.in_proj,
                        block.d_conv,
                        lambda i=i: state.key_value_memory_dict[i][1],
                    )
                )
            scope = raw_prefill_history(bindings)
        with scope:
            y = net(x, inference_params=state).logits[:, -1]
        verify(y.is_mps and torch.isfinite(y).all().item(), "Nonfinite output")
        outputs.append(y.cpu())
        state.seqlen_offset += x.size(1)
        x = y.argmax(-1, keepdim=True)
    return torch.cat(outputs)


@torch.inference_mode()
def run(args):
    verify_source(args.download)
    model = args.name
    revision, config_sha, weights_sha = MODELS[model]
    root = args.cache / "state-spaces" / model
    cfg = root / "config.json"
    weights = root / "pytorch_model.bin"
    if args.download:
        url = f"https://huggingface.co/state-spaces/{model}/resolve/{revision}"
        retrieve(cfg, f"{url}/config.json", config_sha, 1_000_000)
        retrieve(weights, f"{url}/pytorch_model.bin", weights_sha, 6_000_000_000)
    verify(
        digest(cfg) == config_sha and digest(weights) == weights_sha,
        "Wrong weights or config",
    )
    state = torch.load(weights, weights_only=True, map_location="cpu", mmap=True)
    sys.path.insert(0, str(SRC))
    hybrid = bool(json.loads(cfg.read_bytes()).get("attn_layer_idx"))
    with (
        metalport.enable("mps", root=SRC) as counters,
        use_compiler() if hybrid else nullcontext(),
    ):
        from mamba_ssm.models.config_mamba import MambaConfig
        from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
        from mamba_ssm.utils.generation import InferenceParams

        verify(not args.raw_history or hybrid, "Raw history requires hybrid attention")
        config = MambaConfig(**json.loads(cfg.read_bytes()))
        if hybrid:
            with torch.device("meta"):
                net = MambaLMHeadModel(config).eval().half()
            net.to_empty(device="cpu")
        else:
            net = MambaLMHeadModel(config).eval()
        net.load_state_dict(state, strict=True)
        net.cuda()
        verify(next(net.parameters()).is_mps, "Expected CUDA placement on MPS")
        ref = [
            sequence(net, InferenceParams, p, args.steps, args.raw_history)
            for p in PROMPTS
        ]
        agreement = []
        if hybrid:
            for prompt, y in zip(PROMPTS, ref, strict=True):
                tokens = list(prompt) + y.argmax(-1).tolist()[:-1]
                full = (
                    net(torch.tensor([tokens], device="mps"))
                    .logits[0, len(prompt) - 1 :]
                    .cpu()
                )
                verify(
                    full.shape == y.shape and torch.isfinite(full).all(),
                    "Nonfinite full prefix",
                )
                agreement.append(
                    dict(
                        matches=int((full.argmax(-1) == y.argmax(-1)).sum()),
                        relative=float(
                            (full.float() - y.float()).norm() / full.float().norm()
                        ),
                    )
                )
        print(model, "resident", dict(counters.counts), flush=True)
        net.to("meta")
        torch.mps.empty_cache()
        with ExitStack() as stack:
            attach(net, state, stack)
            out = [
                sequence(net, InferenceParams, p, args.steps, args.raw_history)
                for p in PROMPTS
            ]
        verify(all(p.is_meta for p in net.parameters()), "Leaked model weights")
        scan = (
            "grouped_scan/metal" if model.startswith("mamba2") else "gated_scan/metal"
        )
        verify(
            counters.counts[scan] > 0 and counters.counts["tensor.cuda"] > 0,
            "Missing CUDA compatibility route",
        )
        if hybrid:
            verify(counters.counts["flash_rotary/dense"] > 0, "No rotary prefill")
            if args.steps > 1:
                verify(counters.counts["compiler/rotary_pair"] > 0, "No rotary decode")
        if args.steps > 1:
            verify(
                counters.counts["causal_conv1d/update"] > 0,
                "Decode did not exercise convolution updates",
            )
        actual = torch.cat(out)
        expected = torch.cat(ref)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        return dict(
            model=model,
            revision=revision,
            source=REV,
            torch=torch.__version__,
            layers=config.n_layer,
            prefix=agreement,
            raw_history=args.raw_history,
            dtype="float16" if hybrid else "float32",
            prompts=PROMPTS,
            steps=args.steps,
            tokens=actual.argmax(-1).tolist(),
            logits=actual.numel(),
            exact=torch.equal(actual, expected),
            scores=hashlib.sha256(actual.numpy().tobytes()).hexdigest(),
            calls=dict(counters.counts),
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("name", choices=MODELS)
    ap.add_argument("out", type=Path)
    ap.add_argument("--raw-history", action="store_true")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--steps", type=int, default=4)
    args = ap.parse_args()
    verify(1 <= args.steps <= 128, "Expected 1 to 128 generation steps")
    verify(
        os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") == "0"
        and torch.backends.mps.is_available(),
        "MPS required",
    )
    torch.set_num_threads(2)
    data = run(args)
    print(data["model"], data["tokens"], data["exact"])
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
