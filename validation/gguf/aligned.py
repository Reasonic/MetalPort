"""Reuse a common token prefix without moving the model's input between chat roles."""

import argparse
import json
from pathlib import Path
import tempfile
from time import perf_counter

from .benchmark import digest, server


def checkpoint(prompts, microbatch=512, *, logical=False):
    """Pick a whole batch before the first prompt-specific split in b13044."""
    if microbatch not in (128, 256, 512, 768, 1024):
        raise ValueError("Unsupported physical batch")
    if len(prompts) < 2:
        return 0
    shortest = min(map(len, prompts))
    common = next(
        (i for i, column in enumerate(zip(*prompts)) if len(set(column)) > 1),
        shortest,
    )
    # The last two recurrent checkpoints precede the end by microbatch+4
    # and 4 tokens. Keep both the probe and its final 4 tokens shared.
    limit = min(common - 4, shortest - microbatch - 4)
    base, tail = divmod(max(0, limit), 2048)
    return base * 2048 + (0 if logical else tail // microbatch * microbatch)


def prepare(request, first, boundary, *, reuse):
    """Rewind a single llama-server slot before each independent full question."""
    if boundary <= 0 or boundary + 4 > len(first):
        raise ValueError("Invalid prefix boundary")
    probe = first[: boundary + 4]
    # A one-token completion may leave the slot exactly at the end of the
    # probe. Make the disposable tail diverge at the boundary, so it cannot
    # become part of the real request's cache hit. Use an existing token.
    probe[boundary] = next((t for t in probe if t != first[boundary]), first[boundary])
    response = request(
        "completion",
        dict(
            prompt=probe,
            n_predict=1,
            ignore_eos=True,
            temperature=0,
            top_k=1,
            cache_prompt=reuse,
            stream=False,
            seed=71,
        ),
    )
    t = response["timings"]
    cached = t.get("cache_n", 0)
    if (
        response.get("truncated")
        or t["predicted_n"] != 1
        or t["prompt_n"] + cached != len(probe)
        or not 0 <= cached < len(probe)
        or (cached and not reuse)
    ):
        raise ValueError("Invalid checkpoint preparation")
    return cached


def run_group(
    request, prompts, generate, *, microbatch=512, logical=False, chain=False
):
    """Return answers in order. Include preparation and any retry in client time."""
    boundary = checkpoint(prompts, microbatch, logical=logical)
    # If the first prompt is already the longest and the others only change
    # its tail, try its natural checkpoint. Never reorder independent tasks.
    if chain and boundary:
        split = len(prompts[0]) - microbatch - 4
        if all(
            split + 4 < len(p) <= len(prompts[0]) and p[:split] == prompts[0][:split]
            for p in prompts[1:]
        ):
            yield from chain_group(request, prompts, generate, split)
            return
    for i, prompt in enumerate(prompts):
        start = perf_counter()
        restored = prepare(request, prompt, boundary, reuse=i > 0) if boundary else 0
        # An unexpected rewind may have used a different floating point path.
        reuse = bool(boundary and restored == (boundary if i else 0))
        answer = generate(request, prompt, reuse=reuse)
        retry = reuse and answer["cache_n"] != boundary
        if retry:
            answer = generate(request, prompt, reuse=False)
        if answer["cache_n"] != (boundary if reuse and not retry else 0):
            raise ValueError("Unexpected cache use")
        yield dict(
            boundary=boundary,
            restored=restored,
            retry=retry,
            answer=answer,
            elapsed_s=perf_counter() - start,
        )


def chain_group(request, prompts, generate, split):
    """Use the first question to prime the slot. Stop reusing after any miss."""
    ready = False
    for i, prompt in enumerate(prompts):
        start = perf_counter()
        answer = generate(request, prompt, reuse=ready)
        retry = ready and answer["cache_n"] != split
        if retry:
            answer = generate(request, prompt, reuse=False)
        if (not ready or retry) and answer["cache_n"]:
            raise ValueError("Unexpected cache use")
        yield dict(
            boundary=split,
            restored=None,
            retry=retry,
            answer=answer,
            prime=i == 0,
            elapsed_s=perf_counter() - start,
        )
        ready = i == 0 or (ready and not retry)


def user_prompts(request, document, questions):
    """Render each complete user message before finding the common tokens."""
    prompts = []
    for question in questions:
        text = document + "\n\n" + question
        template = request(
            "apply-template", dict(messages=[dict(role="user", content=text)])
        )["prompt"]
        prompts.append(
            request(
                "tokenize",
                dict(content=template, parse_special=True, add_special=False),
            )["tokens"]
        )
    return prompts


def verify_group(request, prompts, generate, results):
    """Check answers after the whole group so controls cannot alter its cache."""
    for prompt, row in zip(prompts, results, strict=True):
        fresh = generate(request, prompt, reuse=False)
        if fresh["cache_n"]:
            raise ValueError("Verification must use a fresh answer")
        answer = row["answer"]
        matched = all(
            answer[key] == fresh[key] for key in ("text", "token_hash", "tokens")
        )
        yield dict(row, exact=matched, answer=answer if matched else fresh)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "model", "document"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--context", type=int, default=18432)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--cpu-ple", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--reuse", action="store_true", help="Try aligned reuse on b13044"
    )
    mode.add_argument(
        "--chain",
        action="store_true",
        help="Use the first question's checkpoint when possible",
    )
    parser.add_argument("--microbatch", choices=(256, 512), default=512, type=int)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Also compute each answer fresh and substitute it if the tokens differ",
    )
    parser.add_argument("questions", nargs="+")
    args = parser.parse_args()
    if args.tokens <= 0 or args.context <= args.tokens:
        parser.error("Invalid context or output length")
    document = args.document.read_text(encoding="utf-8")

    def generate(request, prompt, *, reuse):
        data = request(
            "completion",
            dict(
                prompt=prompt,
                n_predict=args.tokens,
                temperature=0,
                top_k=1,
                cache_prompt=reuse,
                return_tokens=args.verify,
                stream=False,
                seed=71,
            ),
        )
        t = data["timings"]
        cached = t.get("cache_n", 0)
        if data.get("truncated") or t["prompt_n"] + cached != len(prompt):
            raise ValueError("Incomplete input")
        result = dict(text=data["content"], cache_n=cached, tokens=t["predicted_n"])
        if args.verify:
            ids = data["tokens"]
            if len(ids) != result["tokens"] or any(type(i) is not int for i in ids):
                raise ValueError("Incomplete token IDs")
            result["token_hash"] = digest(ids)
        return result

    profile = "plain" if args.microbatch == 512 else "ub256"
    with tempfile.TemporaryFile() as log, server(args, profile, log) as (request, _):
        prompts = user_prompts(request, document, args.questions)
        if max(map(len, prompts)) + args.tokens > args.context:
            parser.error("Question and response exceed the context")
        groups = (
            [prompts] if args.reuse or args.chain else [[prompt] for prompt in prompts]
        )
        for group in groups:
            rows = run_group(
                request, group, generate, microbatch=args.microbatch, chain=args.chain
            )
            if args.verify:
                rows = verify_group(request, group, generate, list(rows))
            for result in rows:
                print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
