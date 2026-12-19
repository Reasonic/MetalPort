"""Replay a decoder with mutable self-attention and read-only encoder projections."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.export import Dim
import transformers as tr
from metalport.benchmark import runtime_info
from metalport.graph import capture_dynamic
from metalport.runtime import session, Unsupported

MODERN = int(tr.__version__.split(".")[0]) >= 5

PROMPTS = (
    ("translate English to French: I like to read in the morning.",),
    (
        "translate English to German: The library is closed.",
        "translate English to French: We walked along the shore until the fog lifted and the ferry appeared.",
    ),
    (
        "summarize: Heavy rain delayed the first train. The second service departed on time. All tickets remain valid until midnight.",
        "translate English to German: Tomorrow is Friday.",
        "question: Who planted the tree? context: Mara planted the tree and Kai watered it.",
    ),
    (
        "question: How many boats returned? context: All five boats returned before sunset.",
    ),
    (
        "summarize: The community garden opened in May. Volunteers now teach a free gardening course on Saturdays. The first class filled in a day.",
        "translate English to French: The door is blue.",
    ),
    (
        "translate English to French: Please call me when you arrive at the hotel.",
        "translate English to German: It snowed.",
        "summarize: A new bus route will connect the airport and the museum from Monday. Buses will leave every thirty minutes and the trip will be free this month.",
    ),
)


def prompt_batch(tokenizer, texts, pad_id):
    samples = [tokenizer.encode(text).ids for text in texts]
    width = max(map(len, samples))
    assert 3 <= width <= 128
    ids = torch.full((len(samples), width), pad_id, dtype=torch.long)
    pad = torch.zeros_like(ids)
    for row, tokens in enumerate(samples):
        ids[row, : len(tokens)] = torch.tensor(tokens)
        pad[row, : len(tokens)] = 1
    return ids.to("mps"), pad.to("mps")


def until_eos(tokens, eos):
    return tokens[: tokens.index(eos) + 1] if eos in tokens else tokens


class Decoder(torch.nn.Module):
    def __init__(self, net, live=False):
        super().__init__()
        self.net = net
        self.live = live

    def forward(self, ids, pos, mask, kv, memory, padding, cross):
        config = self.net.get_decoder().config
        if self.live:
            kv = kv[..., : mask.shape[-1], :]
        cache = tr.EncoderDecoderCache(
            tr.StaticCache(config=config, max_cache_len=kv.size(-2)),
            tr.StaticCache(config=config, max_cache_len=cross.size(-2)),
        )
        for bank, buf in (
            (cache.self_attention_cache, kv),
            (cache.cross_attention_cache, cross),
        ):
            for i, layer in enumerate(bank.layers):
                layer.keys = buf[i, 0]
                layer.values = buf[i, 1]
                layer.device = buf.device
                layer.dtype = buf.dtype
                layer.is_initialized = True
                if MODERN:
                    layer.cumulative_length = pos[:1].clone()
                cache.is_updated[i] = True
        args = (
            dict(cache=cache)
            if MODERN
            else dict(past_key_values=cache, cache_position=pos)
        )
        result = self.net(
            decoder_input_ids=ids,
            decoder_attention_mask=mask,
            encoder_outputs=(memory,),
            attention_mask=padding,
            use_cache=True,
            return_dict=True,
            **args,
        )
        return (result.logits,)


@torch.inference_mode()
def evaluate(a):
    loc = Path(__file__).parent
    small = a.model in {"flan", "bart"}
    lock = json.loads(
        (loc / ("visible-lock.json" if small else "score-lock.json")).read_text()
    )[a.model]
    path = (a.root or Path(".cache/visible" if small else ".cache/continuum")) / a.model
    for fname, field in (
        ("config.json", "config_sha256"),
        ("model.safetensors", "weights_sha256"),
    ):
        with (path / fname).open("rb") as fp:
            assert hashlib.file_digest(fp, "sha256").hexdigest() == lock[field]
    dtype = getattr(torch, a.dtype)
    if a.prompts:
        from tokenizers import Tokenizer

        data = (path / "tokenizer.json").read_bytes()
        assert hashlib.sha256(data).hexdigest() == lock["tokenizer_sha256"]
        tokenizer = Tokenizer.from_str(data.decode())
    net = (
        tr.AutoModelForSeq2SeqLM.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="eager",
            dtype=dtype,
        )
        .eval()
        .to("mps")
    )
    wrapped = Decoder(net, a.live).eval()
    cfg = net.config
    layers = (
        len(net.get_decoder().layers)
        if cfg.model_type == "bart"
        else cfg.num_decoder_layers
    )
    torch.manual_seed(a.seed)

    def batch(b, n, encoded=None):
        if encoded is None:
            x = torch.randint(8, cfg.vocab_size, (b, n), device="mps")
            pad = torch.ones_like(x)
            pad[:, -1] = 0
        else:
            x, pad = encoded
        start = torch.full(
            (b, 1), cfg.decoder_start_token_id, dtype=torch.long, device="mps"
        )
        first = net(
            input_ids=x,
            attention_mask=pad,
            decoder_input_ids=start,
            use_cache=True,
            return_dict=True,
        )
        cache = first.cache if MODERN else first.past_key_values
        cross = torch.stack(
            [
                torch.stack((t.keys, t.values))
                for t in cache.cross_attention_cache.layers
            ]
        )
        kv = cross.new_zeros(
            (*cross.shape[:4], a.capacity + int(a.live), cross.size(-1))
        )
        return start, kv, first.encoder_last_hidden_state, pad, cross, first.logits

    def inputs(ids, step, kv, mem, pad, cross):
        pos = torch.full((1,), step, dtype=torch.long, device="mps")
        width = max(2, min(a.capacity, step + 1)) if a.live else a.capacity
        mask = torch.zeros(ids.size(0), 1, 1, width, dtype=dtype, device="mps")
        mask[..., step + 1 :] = -torch.inf
        return ids, pos, mask, kv, mem, pad, cross

    start, kv, *rest = batch(2, 7)
    b = Dim("batch", min=1, max=3)
    n = Dim("source", min=3, max=128)
    dims = ({0: b}, {}, {0: b}, {2: b}, {0: b, 1: n}, {0: b, 1: n}, {2: b, 4: n})
    if a.live:
        dims[2][3] = Dim("context", min=2, max=a.capacity)
    graph = capture_dynamic(
        wrapped,
        inputs(start, 3 if a.live else 0, kv, *rest[:-1]),
        dims,
        mutable_inputs=(3,),
        state_mode="journal",
        fuse_attention="auto",
    )
    print("sites", graph.fusions, "native", graph.native_sdpa_sites, flush=True)
    if MODERN and cfg.model_type == "t5":
        assert graph.fusions == 2 * layers
    rows = []
    with session("mps") as stats:
        for trial in range(a.trials):
            size = 1 + trial % 3
            n = 3 + ((trial * 17 + 7) % 126)
            encoded = None
            if a.prompts:
                encoded = prompt_batch(tokenizer, PROMPTS[trial], cfg.pad_token_id)
                size, n = encoded[0].shape
            ids, kv, mem, pad, cross, first = batch(size, n, encoded)
            orig = cross.clone()
            ref = kv.clone()
            history = ids
            matched = 0
            maximum = 0.0
            for i in range(a.steps):
                args = inputs(ids, i, kv, mem, pad, cross)
                (target,) = wrapped(*inputs(ids, i, ref, mem, pad, cross))
                (got,) = graph.replay(*args)
                assert torch.equal(got, target) and torch.equal(kv, ref)
                assert torch.equal(cross, orig)
                baseline = (
                    first
                    if i == 0
                    else net(
                        encoder_outputs=(mem,),
                        attention_mask=pad,
                        decoder_input_ids=history,
                        use_cache=False,
                        return_dict=True,
                    ).logits[:, -1:]
                )
                diff = (
                    got.float() - baseline.float()
                ).norm() / baseline.float().norm().clamp_min(1e-7)
                assert torch.isfinite(diff)
                maximum = max(maximum, diff.item())
                ids = got[:, -1, :].argmax(-1, keepdim=True)
                matched += int(
                    (ids == baseline[:, -1, :].argmax(-1, keepdim=True)).sum().item()
                )
                history = torch.cat((history, ids), 1)
            before = kv.clone()
            for bad in (-1, a.capacity):
                try:
                    graph.replay(*inputs(ids, bad, kv, mem, pad, cross))
                except Unsupported:
                    pass
                else:
                    raise AssertionError("accepted invalid cache position")
                assert torch.equal(kv, before) and torch.equal(cross, orig)
            row = dict(
                batch=size,
                source=n,
                steps=a.steps,
                matched=matched,
                total=a.steps * size,
                max_relative=maximum,
                rejected=2,
            )
            if a.prompts:
                # Compare complete greedy sequences, ignoring padding after EOS.
                expected = net.generate(
                    input_ids=encoded[0],
                    attention_mask=pad,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=a.steps,
                )

                def sequences(t):
                    return [until_eos(x, cfg.eos_token_id) for x in t[:, 1:].tolist()]

                actual = sequences(history)
                reference = sequences(expected)
                row.update(
                    lengths=pad.sum(-1).tolist(), generated=actual, reference=reference
                )
            print(row, flush=True)
            rows.append(row)
    assert graph.replays == a.steps * a.trials
    assert stats["compiler/score_epilogue"] == graph.replays * graph.fusions
    return dict(
        model=lock["model"],
        revision=lock["revision"],
        seed=a.seed,
        capacity=a.capacity,
        live=a.live,
        dtype=a.dtype,
        prompts=a.prompts,
        software=runtime_info(torch),
        transformers=tr.__version__,
        sites=graph.fusions,
        calls=stats["compiler/score_epilogue"],
        cached_exact=graph.replays,
        rows=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("model", choices=["flan", "flanbase", "t5base", "bart"])
    p.add_argument("--root", type=Path)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--capacity", type=int, default=64)
    p.add_argument(
        "--live",
        action="store_true",
        help="Slice the decoder cache to the occupied width (minimum two)",
    )
    p.add_argument("--trials", type=int, default=8)
    p.add_argument(
        "--prompts",
        action="store_true",
        help="Use six text batches and check greedy generate() through EOS",
    )
    p.add_argument("--seed", type=int, default=41730)
    p.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    a = p.parse_args()
    if a.prompts:
        if a.model not in {"flanbase", "t5base"}:
            p.error("--prompts requires flanbase or t5base with tokenizer.json")
        a.trials = len(PROMPTS)
    if a.live and a.capacity < 5:
        p.error("--live needs a capacity of at least five")
    assert (
        __debug__
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
        and 0 < a.steps <= a.capacity
        and a.trials > 0
    )
    torch.set_num_threads(1)
    result = evaluate(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if a.prompts:
        assert all(r["generated"] == r["reference"] for r in result["rows"]), (
            "Generation mismatch"
        )
    assert all(row["matched"] == row["total"] for row in result["rows"]), (
        "Uncached token mismatch"
    )


if __name__ == "__main__":
    main()
