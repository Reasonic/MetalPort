"""Separate upstream hybrid cache policy from rotary and parameter streaming."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

import metalport
from metalport.compiler import use_compiler

from .mamba_stream import MODELS, SRC, digest, verify, verify_source


@torch.inference_mode()
def check(args):
    verify_source()
    name = "mamba2attn-2.7b"
    model = args.cache / "state-spaces" / name
    path = model / "pytorch_model.bin"
    _, cfg_sha, weight_sha = MODELS[name]
    verify(
        digest(path) == weight_sha and digest(model / "config.json") == cfg_sha,
        "Wrong checkpoint",
    )
    cfg = json.loads((model / "config.json").read_text())
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    sys.path.insert(0, str(SRC))
    with metalport.enable("mps", root=SRC), use_compiler():
        from mamba_ssm.modules.mha import MHA
        from mamba_ssm.utils.generation import InferenceParams

        g = torch.Generator().manual_seed(472)
        report = []
        for i in cfg["attn_layer_idx"]:
            prefix = f"backbone.layers.{i}.mixer."
            attn = MHA(embed_dim=cfg["d_model"], layer_idx=i, **cfg["attn_cfg"]).eval()
            attn.load_state_dict(
                {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)},
                strict=True,
            )
            attn = attn.cuda()
            for n in (1, 5, 10):
                x = torch.randn(1, n + 1, cfg["d_model"], generator=g).to("mps")
                full = attn(x)[:, -1:]
                pos = x[:, :n]
                projected = attn.in_proj(pos).transpose(1, 2)
                convolved = F.conv1d(
                    projected,
                    attn.conv1d.weight,
                    attn.conv1d.bias,
                    padding=3,
                    groups=projected.size(1),
                )[..., :n]
                cache = InferenceParams(n + 1, 1)
                attn(pos, inference_params=cache)
                cache.seqlen_offset = n
                kv, conv = cache.key_value_memory_dict[i]
                torch.testing.assert_close(conv, F.pad(convolved, (4 - n, 0)))
                saved = kv[:, :n].clone()
                original = attn(x[:, n:], inference_params=cache)
                # Restore the identical K/V prefix and change only the convolution history.
                kv[:, :n].copy_(saved)
                conv.copy_(F.pad(projected, (4 - n, 0)))
                control = attn(x[:, n:], inference_params=cache)

                def delta(value):
                    return float((value - full).norm() / full.norm())

                report.append(
                    dict(
                        layer=i,
                        length=n,
                        upstream=delta(original),
                        raw_history=delta(control),
                    )
                )
        return dict(torch=torch.__version__, rows=report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = check(args)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for key in ("upstream", "raw_history"):
        values = [r[key] for r in data["rows"]]
        print(key, min(values), max(values))


if __name__ == "__main__":
    main()
