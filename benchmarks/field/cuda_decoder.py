"""A standalone CUDA graph client. Run via MetalPort's compiler from a trusted checkout."""

from pathlib import Path
import sys

import torch
import transformers as tr


@torch.inference_mode()
def main(path):
    model = (
        tr.AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.float32,
            attn_implementation="sdpa",
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        )
        .eval()
        .to("cuda")
    )
    tokens = torch.tensor([[1]], device="cuda")
    index = torch.zeros(1, dtype=torch.int64, device="cuda")
    position = torch.zeros_like(tokens)
    bias = torch.full((1, 1, 1, 64), -torch.inf, device="cuda")
    bias[..., 0].zero_()
    current, control = [
        tr.StaticCache(config=model.config, max_cache_len=64) for _ in range(2)
    ]
    modern = int(tr.__version__.split(".")[0]) >= 5

    def decode(cache):
        options = (
            dict(cache=cache)
            if modern
            else dict(past_key_values=cache, cache_position=index)
        )
        return model(
            input_ids=tokens,
            position_ids=position,
            attention_mask=bias,
            use_cache=True,
            **options,
        ).logits

    for cache in (current, control):
        decode(cache)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        logits = decode(current)
    maximum = 0.0
    for i in range(1, 33):
        position.fill_(i)
        index.fill_(i)
        bias[..., i].zero_()
        target = decode(control)
        g.replay()
        ref, y = target.cpu(), logits.cpu()
        error = float((y - ref).norm() / ref.norm().clamp_min(1e-12))
        assert error <= 0.00005 and ref.argmax() == y.argmax()
        maximum = max(maximum, error)
        tokens.fill_(int(ref.argmax()))
    print("Matched 32 positions, maximum relative logit error", maximum)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
