"""Real decoder replay with bounded ring storage and an independent append-only control."""

from pathlib import Path
import argparse, hashlib, json
import torch
import transformers as tr
from metalport.window_cache import WindowCache
from metalport.graph import capture_with_backend
from .graph_generate import PROMPTS


class DecoderCache(tr.DynamicCache):
    def __init__(self, window, ring):
        super().__init__()
        self.window = window
        self.ring = ring
        self.data = {}
        self.step = 0

    def get_seq_length(self, *args, **kwargs):
        return self.step

    def update(self, k, v, layer_idx, *args, **kwargs):
        i = layer_idx
        assert k.shape == v.shape and k.shape[0] == k.shape[2] == 1
        if self.ring:
            if i not in self.data:
                self.data[i] = WindowCache(
                    1, k.shape[1], k.shape[-1], self.window, dtype=k.dtype
                )
            bank = self.data[i]
            bank.append([0], [self.step], k[:, :, 0], v[:, :, 0])
            pos, keys, values = bank.read(0)
            assert pos.tolist() == list(
                range(max(0, self.step + 1 - self.window), self.step + 1)
            )
            return keys[None], values[None]
        prev = self.data.get(i)
        self.data[i] = (
            (k, v)
            if prev is None
            else tuple(torch.cat((a, b), 2) for a, b in zip(prev, (k, v)))
        )
        return tuple(t[:, :, -self.window :].contiguous() for t in self.data[i])


def check(model, tokens, window):
    ring, control = (DecoderCache(window, r) for r in (True, False))
    modern = int(tr.__version__.split(".")[0]) >= 5
    steps = 3 * window + 2
    for step in range(steps):
        i = torch.tensor([[step]], device="mps")
        bias = torch.zeros(1, 1, 1, min(step + 1, window), device="mps")
        logits = []
        for cache in (control, ring):
            cache.step = step
            opts = (
                dict(cache=cache)
                if modern
                else dict(past_key_values=cache, cache_position=i[0])
            )
            logits.append(
                model(
                    input_ids=tokens,
                    attention_mask=bias,
                    position_ids=i,
                    use_cache=True,
                    **opts,
                ).logits
            )
        assert torch.isfinite(logits[0]).all() and torch.equal(*logits), step
        assert len(ring.data) == len(control.data) == model.config.num_hidden_layers
        for layer, bank in ring.data.items():
            for actual, want in zip(bank.read(0)[1:], control.data[layer]):
                assert torch.equal(actual, want[0, :, -window:]), (step, layer)
        tokens = logits[0].argmax(-1)
    return dict(window=window, steps=steps, layers=len(control.data), exact=True)


def isolate(model, tok):
    rows = []
    h = model.gpt_neox
    norm = h.layers[0].input_layernorm
    import torch.nn.functional as F

    for idx, prompt in enumerate(PROMPTS):
        ids = tok(prompt, return_tensors="pt").input_ids[:, -1:].to("mps")
        x = h.embed_in(ids)

        def prefix(t):
            embed = h.embed_in(t)
            z = norm(embed)
            return embed, z, h.layers[0].attention.query_key_value(z)

        g, (emb, out, projection) = capture_with_backend("mpsgraph", prefix, ids)
        g.replay()
        assert torch.equal(x, emb)
        ref = norm(x)
        eager_projection = h.layers[0].attention.query_key_value(ref)
        cpu = F.layer_norm(
            x.cpu().double(),
            norm.normalized_shape,
            norm.weight.cpu().double(),
            norm.bias.cpu().double(),
            norm.eps,
        )
        rows.append(
            dict(
                index=idx,
                projection_exact=torch.equal(projection, eager_projection),
                projection_error=float((projection - eager_projection).abs().max()),
                embedding_exact=True,
                normalization_exact=torch.equal(out, ref),
                max_abs=float((out - ref).abs().max()),
                eager_fp64=float((ref.cpu().double() - cpu).abs().max()),
                compiled_fp64=float((out.cpu().double() - cpu).abs().max()),
            )
        )
        g.reset()
    return rows


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    opts = dict(local_files_only=True, trust_remote_code=False)
    m = (
        tr.AutoModelForCausalLM.from_pretrained(
            a.source,
            attn_implementation="sdpa",
            dtype=torch.float32,
            use_safetensors=True,
            **opts,
        )
        .eval()
        .to("mps")
    )
    tok = tr.AutoTokenizer.from_pretrained(a.source, **opts)
    with (a.source / "model.safetensors").open("rb") as f:
        result = dict(
            model=m.config.model_type,
            sha256=hashlib.file_digest(f, "sha256").hexdigest(),
            torch=torch.__version__,
            transformers=tr.__version__,
        )
    if hasattr(m, "gpt_neox"):
        result["probes"] = isolate(m, tok)
        a.dest.write_text(json.dumps(result, indent=2))
    result["windows"] = [check(m, torch.tensor([[7]], device="mps"), w) for w in (3, 7)]
    a.dest.write_text(json.dumps(result, indent=2))
    print(result["windows"])


if __name__ == "__main__":
    main()
