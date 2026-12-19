"""Replay pretrained classifiers with grouped max pooling and occupancy updates."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import traceback

import torch
import torchvision
from torchvision import models

import metalport
from metalport.graph import capture_dynamic
from metalport.runtime import Unsupported, session

WEIGHTS = {
    "regnet_y_400mf": (
        "regnet_y_400mf-e6988f5f.pth",
        "e6988f5f63bacaf2c7892bc976124af9a793329c69cff22f4d5e0d262b99eb3d",
    ),
    "regnet_x_400mf": (
        "regnet_x_400mf-62229a5f.pth",
        "62229a5ff3d944ad793b874a78d77a2b32fae1d392b4084b3449316e58fd3e5a",
    ),
    "maxvit_t": (
        "maxvit_t-bc5ab103.pth",
        "bc5ab103d47a7c6c02dc35bf65796b3a6cccf3d51bce330326dbdc634a3ac0e1",
    ),
    "swin_v2_t": (
        "swin_v2_t-b137f0e2.pth",
        "b137f0e2d744bbe1e82ad10ddb8dc938676cf04a4332eae66e45c2048ac09711",
    ),
    "mnasnet0_75": (
        "mnasnet0_75-7090bc5f.pth",
        "7090bc5fe9964b0c007a80abd6fb8329d269bef54d231010aecbc73e98f7e34b",
    ),
    "shufflenet_v2_x1_5": (
        "shufflenetv2_x1_5-3c479a10.pth",
        "3c479a100c0e773dfe390792eb6b413f0b4f8f7a829c19652e950a4cb7b5c3f0",
    ),
    "efficientnet_v2_s": (
        "efficientnet_v2_s-dd5fe13b.pth",
        "dd5fe13b1d60ec15317ccc8ca158186e134d3366c3dde9cb9a4e301f2dc66c74",
    ),
    "convnext_tiny": (
        "convnext_tiny-983f1562.pth",
        "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d",
    ),
    # Reserved until after development on the first eight checkpoints.
    "convnext_small": (
        "convnext_small-0c510722.pth",
        "0c510722adfd92966a2bd72b92f785ca05966bbac03cafe2f7a90b1f54bfab9a",
    ),
    "swin_v2_s": (
        "swin_v2_s-637d8ceb.pth",
        "637d8ceb3e2d62644d005f96e24280aeba5c433c03c7cc0f9d842d202b87fd9f",
    ),
    "regnet_y_800mf": (
        "regnet_y_800mf-58fc7688.pth",
        "58fc7688c80cd45c784f369face9f800d8bafa1d5b4d0cb1661022af25c2fffa",
    ),
    "efficientnet_b4": (
        "efficientnet_b4_rwightman-23ab8bcd.pth",
        "23ab8bcd5bdbef61a7a43b91adcad81f622fd7f36fb4935a569828d77888c44e",
    ),
}


class Grouped(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, groups, bank, seen, query):
        logits = self.model(images)
        bank.index_reduce_(0, groups, logits.softmax(-1), "amax", include_self=True)
        seen.index_fill_(0, groups, 1)
        return logits, bank.index_select(0, query)


@torch.inference_mode()
def check(name, args):
    file, digest = WEIGHTS[name]
    path = args.cache / file
    if args.download and not path.exists():
        torch.hub.download_url_to_file(
            "https://download.pytorch.org/models/" + file, str(path), hash_prefix=digest
        )
    with path.open("rb") as f:
        sha = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    if sha.hexdigest() != digest:
        raise ValueError(f"Checkpoint mismatch for {name}")
    model = models.get_model(name, weights=None)
    model.load_state_dict(
        torch.load(path, weights_only=True, map_location="cpu"), strict=True
    )
    with metalport.enable("mps"):
        net = Grouped(model).eval().cuda()
    assert next(net.parameters()).device.type == "mps"
    rng = torch.Generator().manual_seed(args.seed)

    def batch(ids):
        images = torch.randn(len(ids), 3, 224, 224, generator=rng)
        return images.to("mps"), torch.tensor(ids, device="mps")

    bank = torch.zeros(6, 1000, device="mps")
    seen = torch.zeros(6, dtype=torch.int32, device="mps")
    query = torch.tensor([3, 1, 4, 3], device="mps")
    n = torch.export.Dim("batch", min=1, max=4)
    graph = capture_dynamic(
        net,
        (*batch([0, 1]), bank, seen, query),
        ({0: n}, {0: n}, {}, {}, {}),
        mutable_inputs=(2, 3),
        state_mode="journal",
        fuse_attention=False,
    )
    expected = bank.cpu().clone()
    occupied = seen.cpu().clone()
    error = pool_error = 0.0
    examples = 0
    with session("mps") as counts:
        for ids in ([3], [1, 3, 1], [4, 2]):
            images, groups = batch(ids)
            before = bank.clone(), seen.clone()
            try:
                graph.replay(images, groups, bank, seen, query + 6)
            except Unsupported as exc:
                assert "index" in str(exc).lower(), str(exc)
            else:
                raise AssertionError("accepted invalid query")
            assert torch.equal(before[0], bank) and torch.equal(before[1], seen)
            actual, selected = graph.replay(images, groups, bank, seen, query)
            ref = net.model(images)
            torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-5)
            assert torch.equal(actual.topk(5).indices, ref.topk(5).indices)
            for row, probs in zip(ids, ref.softmax(-1).cpu(), strict=True):
                expected[row] = torch.maximum(expected[row], probs)
                occupied[row] = 1
            torch.testing.assert_close(bank.cpu(), expected, rtol=1e-5, atol=1e-7)
            assert torch.equal(occupied, seen.cpu()) and torch.equal(
                selected, bank.index_select(0, query)
            )
            error = max(error, float((actual - ref).abs().max()))
            pool_error = max(pool_error, float((bank.cpu() - expected).abs().max()))
            examples += len(ids)
        assert graph.replays == 3 and counts["graph/journal_restore"] == 3
        assert counts["graph/index_reduce_scatter"] == 6
    return dict(
        examples=examples,
        replays=graph.replays,
        restores=3,
        logit_error=error,
        pool_error=pool_error,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--only", choices=WEIGHTS)
    parser.add_argument("--seed", type=int, default=93871)
    args = parser.parse_args()
    if (
        not __debug__
        or not torch.backends.mps.is_available()
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"
    ):
        raise RuntimeError("Use MPS with assertions and no implicit fallback")
    args.cache.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    data = dict(
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        seed=args.seed,
        models={},
    )
    errors = []
    for name in [args.only] if args.only else WEIGHTS:
        try:
            info = check(name, args)
            print("OK", name, info, flush=True)
        except Exception as exc:
            traceback.print_exc()
            errors.append(name)
            info = dict(error=str(exc)[:300])
            print("FAIL", name, info, flush=True)
        data["models"][name] = info
        gc.collect()
        torch.mps.empty_cache()
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
