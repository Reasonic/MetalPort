"""CPU oracles for the frozen small configurations. No MetalPort imports."""

from pathlib import Path
import hashlib
import json
import sys
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCK = HERE / ("extra.json" if sys.argv[2:] == ["extra"] else "lock.json")
PLAN = json.loads(LOCK.read_bytes())


def norm(s, x, p):
    return F.layer_norm(x, x.shape[-1:], s[p + ".weight"], s[p + ".bias"])


def linear(s, x, p):
    return F.linear(x, s[p + ".weight"], s.get(p + ".bias"))


def rwkv(s, tokens, targets):
    x = norm(s, s["emb.weight"][tokens], "blocks.0.ln0")
    time = torch.arange(tokens.size(1))
    lag = (time[:, None] - time[None, :]).unsqueeze(-1)
    for i in range(3):
        layer = f"blocks.{i}."
        for j, part in enumerate(("att", "ffn"), 1):
            p = layer + part + "."
            z = norm(s, x, layer + "ln" + str(j))
            prev = F.pad(z[:, :-1], (0, 0, 1, 0))

            def mix(name):
                a = s[p + "time_mix_" + name[0]]
                return linear(s, z * a + prev * (1 - a), p + name)

            g = mix("receptance").sigmoid()
            key = mix("key")
            if part == "att":
                # Explicit all-pairs weights instead of the streaming CUDA recurrence.
                bias = torch.where(
                    lag == 0, s[p + "time_first"], -(lag - 1) * s[p + "time_decay"].exp()
                )
                score = key[:, None] + bias.masked_fill(lag < 0, -torch.inf)
                v = (score.softmax(2) * mix("value")[:, None]).sum(2)
                x = x + linear(s, g * v, p + "output")
            else:
                x = x + g * linear(s, key.relu().square(), p + "value")
    logits = linear(s, norm(s, x, "ln_out"), "head")
    return [logits, F.cross_entropy(logits.flatten(0, 1), targets.flatten())]


def ladder(s, tokens, pos):
    x = s["tok_embeddings.weight"][tokens]
    n = pos.numel()
    angles = pos[:, None] / (10000 ** (torch.arange(16) / 16))

    def rotate(z):
        a = torch.view_as_complex(z.reshape(1, n, -1, 16, 2).contiguous())
        return torch.view_as_real(a * torch.exp(1j * angles[:, None])).flatten(-2).transpose(1, 2)

    def rms(z, p):
        return F.rms_norm(z, (128,), s[p + ".weight"], eps=1e-5)

    att = mlp = 0
    for i in range(3):
        p = f"layers.{i}."
        x = x + att
        q, k, v = linear(s, rms(x, p + "attention_norm"), p + "attention.wqkv").split(
            (128, 64, 64), -1
        )
        q = rotate(q)
        k = rotate(k).repeat_interleave(2, 1)
        v = v.view(1, n, 2, 32).transpose(1, 2).repeat_interleave(2, 1)
        score = q @ k.transpose(-2, -1) / 32**0.5
        prob = score.masked_fill(pos[:, None] < pos[None, :], -torch.inf).softmax(-1)
        att = linear(s, (prob @ v).transpose(1, 2).reshape(1, n, -1), p + "attention.wo")
        x = x + mlp
        u, g = linear(s, rms(x, p + "ffn_norm"), p + "feed_forward.w1").chunk(2, -1)
        mlp = linear(s, u * F.silu(g), p + "feed_forward.w2")
    return [linear(s, rms(x + att + mlp, "norm"), "output")]


def conv(s, x, p, stride=1):
    return F.conv2d(x, s[p + ".weight"], s.get(p + ".bias"), stride=stride, padding=1)


def ssn(s, img):
    b = img.size(0)
    coords = torch.arange(32)
    xy = torch.stack(torch.meshgrid(coords, coords, indexing="ij"))
    x = torch.cat((img * 0.26, xy.expand(b, -1, -1, -1) * (2.5 / 8)), 1)
    z = x
    features = [x]
    for stage in range(1, 4):
        if stage > 1:
            z = F.max_pool2d(z, 3, 2, 1)
        for j in range(2):
            p = f"scale{stage}.{j + int(stage > 1)}."
            z = conv(s, z, p + "0")
            z = F.batch_norm(
                z, *[s[p + "1." + k] for k in ("running_mean", "running_var", "weight", "bias")]
            ).relu()
        features.append(F.interpolate(z, (32, 32), mode="bilinear", align_corners=False))
    z = conv(s, torch.cat(features, 1), "output_conv.0").relu()
    pixels = torch.cat((z, x), 1)
    means = F.avg_pool2d(pixels, 8).flatten(2)
    pixels = pixels.flatten(2)
    # Compare against all 16 centers, masking out non-neighbors.
    areas = torch.arange(16)
    centers = torch.stack((areas // 4, areas % 4), 1)
    invalid = (centers[:, :, None] - xy.flatten(1) // 8).abs().amax(1) > 1
    for _ in range(3):
        distances = (pixels[:, :, None] - means[:, :, :, None]).square().sum(1)
        weights = distances.masked_fill(invalid, torch.inf).neg().softmax(1)
        means = (pixels @ weights.transpose(1, 2)) / (weights.sum(-1)[:, None] + 1e-16)
    return [weights, weights.argmax(1)]


def nat(s, x):
    x = conv(s, conv(s, x, "patch_embed.proj.0", 2), "patch_embed.proj.1", 2)
    x = norm(s, x.permute(0, 2, 3, 1), "patch_embed.norm")
    for stage, depth in enumerate((1, 1, 2, 1)):
        prefix = f"levels.{stage}."
        for j in range(depth):
            p = prefix + f"blocks.{j}."
            _, h, w, c = x.shape
            a = norm(s, x, p + "norm1")
            a = F.pad(a, (0, 0, 0, max(0, 3 - w), 0, max(0, 3 - h)))
            n = a.size(1)
            q, k, v = (
                linear(s, a, p + "attn.qkv").reshape(n, n, 3, c // 32, 32).permute(2, 3, 0, 1, 4)
            )
            coord = torch.arange(n)
            start = (coord - 1).clamp(0, n - 3)
            indices = start[:, None] + torch.arange(3)
            rel = indices - coord[:, None] + 2

            def window(t, index):
                return t[:, index[:, None, :, None], index[None, :, None, :]].flatten(3, 4)

            scores = (q.unsqueeze(-2) * window(k, indices)).sum(-1) / 32**0.5
            probs = (scores + window(s[p + "attn.rpb"], rel)).softmax(-1)
            out = (probs.unsqueeze(-1) * window(v, indices)).sum(-2)
            x = x + linear(
                s, out.permute(1, 2, 0, 3).reshape(1, n, n, c)[:, :h, :w], p + "attn.proj"
            )
            y = linear(s, norm(s, x, p + "norm2"), p + "mlp.fc1")
            x = x + linear(s, F.gelu(y), p + "mlp.fc2")
        if stage < 3:
            z = conv(s, x.permute(0, 3, 1, 2), prefix + "downsample.reduction", 2)
            x = norm(s, z.permute(0, 2, 3, 1), prefix + "downsample.norm")
    return [linear(s, norm(s, x, "norm").mean((1, 2)), "head")]


def pretrained(name):
    from transformers import AutoModelForCausalLM

    path = ROOT / ".cache/transfer1/project" / name
    for rel, meta in PLAN["files"].items():
        if rel.startswith(name + "/"):
            assert hashlib.sha256((path.parent / rel).read_bytes()).hexdigest() == meta["sha256"]
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, attn_implementation="eager", dtype=torch.float32
    ).eval()
    return lambda s, tokens: [model(tokens, use_cache=False).logits]


@torch.inference_mode()
def main(tag, subset="all"):
    torch.set_num_threads(1)
    out = ROOT / "outputs/transfer1" / tag
    summary = {}
    passed = True
    references = {"rwkv": rwkv, "ladder": ladder, "ssn": ssn, "nat": nat}
    for name in PLAN["models"]:
        if subset == "half" and name in references:
            continue
        fn = references[name] if name in references else pretrained(name)
        info = json.loads((out / f"{name}.json").read_text())
        assert info["completed"] and info["lock"] == hashlib.sha256(LOCK.read_bytes()).hexdigest()
        s = torch.load(out / f"{name}.pt", map_location="cpu", weights_only=True)
        assert [r["n"] for r in info["rows"]] == PLAN["models"][name]["inputs"]
        for row in info["rows"]:
            n = row["n"]
            record = torch.load(out / f"{name}-{n}.pt", map_location="cpu", weights_only=True)
            gold = fn(s, *record["inputs"])
            checks = []
            count, key = {
                "rwkv": (3, "llvm_metal"),
                "ladder": (6, "llvm_metal"),
                "nat": (10, "llvm_metal"),
                "ssn": (3, "llvm_metal"),
                "pythia": (6, "fx_attention"),
                "smollm": (30, "fx_attention"),
            }[name]
            assert row["calls"]["compiler/" + key] == count
            for actual, expected in zip(record["outputs"], gold, strict=True):
                assert actual.shape == expected.shape and expected.isfinite().all()
                delta = (actual.float() - expected.float()).abs()
                err = float(delta.norm() / expected.float().norm().clamp_min(1e-12))
                ok = err < (0.01 if name not in references else 0.0001)
                metrics = dict(relative_l2=err, max_abs=delta.max().item())
                if not expected.is_floating_point():
                    ok = torch.equal(actual, expected)
                    metrics["exact"] = ok
                elif expected.ndim > 1 and name != "ssn":
                    top = actual.argmax(-1) == expected.argmax(-1)
                    metrics.update(
                        tied_maxima=int(((actual == actual.amax(-1, True)).sum(-1) > 1).sum()),
                        top1_matches=top.sum().item(),
                        decisions=top.numel(),
                    )
                    ok &= top.all().item()
                metrics["passed"] = ok
                checks.append(metrics)
                passed &= ok
            print(name, n, checks, flush=True)
            row["checks"] = checks
        summary[name] = info
    (out / f"results-{subset}.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main(*sys.argv[1:])
