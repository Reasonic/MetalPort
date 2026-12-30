"""Isolated b13044 Metal backends. Never replace a system library."""

import hashlib
import shutil

from argparse import Namespace
from pathlib import Path
import tempfile
from . import build_moe, benchmark, build_tiled

SERVER = "4f93ed7028b726f0df2db407d81621d939c7afff92625abd48ae1bba8f74bed6"
STOCK = "178f2857317a35509ebbb61cb0faa7db91cb395f778b16cbddf3d244f6db446c"
PROFILE = "b4096+ub2048"
VARIANTS = build_tiled.VARIANTS


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_binary(directory, *, stock):
    binary = directory / "llama-server"
    library = directory / "libggml-metal.1.dylib"
    if sha(binary) != SERVER:
        raise ValueError("Expected the official b13044 macOS arm64 llama-server")
    if (
        not library.samefile(directory / build_moe.LIBRARY)
        or (sha(library) == STOCK) != stock
    ):
        raise ValueError("Unexpected b13044 Metal library or symlink")
    return binary.resolve()


def build(args):
    check_binary(args.release, stock=True)
    build_moe.build(args, VARIANTS, build_tiled.HASHES, build_tiled.patch_sources)
    stock = args.out / "stock"
    shutil.copytree(
        args.release,
        stock,
        symlinks=True,
        ignore=lambda _, names: [
            n for n in names if n != "llama-server" and not n.endswith(".dylib")
        ],
    )
    for name in ("stock", *VARIANTS):
        check_binary(args.out / name, stock=name == "stock")
    print(f"Built isolated Metal backends in {args.out}")


def model_hashes(model):
    """Bind comparisons to the contents of both Qwen4 shards."""
    import re

    m = re.fullmatch(r"(.+)-([0-9]{5})-of-([0-9]{5})\.gguf", model.name)
    if not m:
        return [sha(model)]
    n = int(m[3])
    if int(m[2]) != 1 or n < 1:
        raise ValueError("Pass the first GGUF shard")
    return [
        sha(model.with_name(f"{m[1]}-{i:05d}-of-{n:05d}.gguf")) for i in range(1, n + 1)
    ]


def _complete(model, root, name, text, context, tokens_limit):
    ctx = Namespace(
        server=check_binary(root / name, stock=name == "stock"),
        model=model,
        cpu_ple=True,
        context=context,
    )
    with (
        tempfile.TemporaryFile() as log,
        benchmark.server(ctx, PROFILE, log) as (request, _),
    ):
        prompt = request(
            "apply-template", {"messages": [{"role": "user", "content": text}]}
        )["prompt"]
        # The template drops a start token that the model wants. llama-server adds it to chats again.
        ids = request(
            "tokenize", dict(content=prompt, parse_special=True, add_special=True)
        )["tokens"]
        if not ids or len(ids) + tokens_limit > context:
            raise ValueError("Prompt and output budget exceed --context")
        result = request(
            "completion",
            dict(
                prompt=ids,
                temperature=0,
                top_k=1,
                seed=71,
                n_predict=tokens_limit,
                cache_prompt=False,
                return_tokens=True,
                stream=False,
            ),
        )
        timing = result["timings"]
        tokens = result["tokens"]
        if (
            result.get("truncated")
            or timing.get("cache_n")
            or timing.get("draft_n")
            or timing["prompt_n"] != len(ids)
            or not isinstance(tokens, list)
            or not tokens
            or len(tokens) > tokens_limit
            or len(tokens) != timing["predicted_n"]
            or not all(type(i) is int and i >= 0 for i in tokens)
            or not isinstance(result["content"], str)
        ):
            raise ValueError("Invalid generation or context accounting")
        return ids, tokens, result["content"]


def generate(
    model,
    prompt,
    *,
    backend,
    variant="packed",
    context=18432,
    max_tokens=512,
    verify=False,
):
    """Generate a local greedy response with a trusted MetalPort GGUF build.

    With verify=True, compare input IDs, response IDs and text against
    stock before returning. Each backend runs in a separate local process.
    """
    if variant not in VARIANTS or type(verify) is not bool:
        raise ValueError("Invalid backend settings")
    if (
        type(max_tokens) is not int
        or type(context) is not int
        or not 0 < max_tokens < context
    ):
        raise ValueError("Use a positive output budget smaller than the context")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a nonempty prompt")
    root = Path(backend)
    model = Path(model)
    if not model.is_file():
        raise ValueError("Missing model file")
    ref = (
        _complete(model, root, "stock", prompt, context, max_tokens) if verify else None
    )
    answer = _complete(model, root, variant, prompt, context, max_tokens)
    if verify and answer != ref:
        raise ValueError(
            "Stock and optimized greedy outputs differ. Response withheld."
        )
    return answer[2]
