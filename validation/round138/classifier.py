"""Full InternImage-T inference with the original model and published weights."""

from contextlib import redirect_stdout
from importlib import import_module
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

from PIL import Image
from safetensors.torch import load_file
import torch
from torchvision.transforms import (
    CenterCrop,
    Compose,
    InterpolationMode,
    Normalize,
    Resize,
    ToTensor,
)
import yaml

import metalport
from metalport.compiler import use_compiler

ROOT = Path(".cache/round138").resolve()
folder = ROOT / "InternImage/classification"
sys.path.insert(0, str(folder))
mode = sys.argv[1]
cfg = yaml.safe_load((folder / "configs/internimage_t_1k_224.yaml").read_text())[
    "MODEL"
]
settings = {k.lower(): v for k, v in cfg["INTERN_IMAGE"].items()}
preprocess = Compose(
    [
        Resize(256, interpolation=InterpolationMode.BICUBIC),
        CenterCrop(224),
        ToTensor(),
        Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)
with Image.open(ROOT / "hub/images/dog.jpg") as image:
    x = preprocess(image.convert("RGB")).unsqueeze(0).to("mps")
weights = load_file(ROOT / "model.safetensors")
assert all(k.startswith("model.") for k in weights)
with (
    use_compiler(),
    metalport.enable("mps", root=folder, placement=mode) as state,
    torch.inference_mode(),
):
    with redirect_stdout(sys.stderr):
        cls = import_module("models.intern_image").InternImage
        net = cls(**settings, drop_path_rate=cfg["DROP_PATH_RATE"])
        net.load_state_dict(
            {k.removeprefix("model."): v for k, v in weights.items()}, strict=True
        )
        net.eval().to("mps")
    f = import_module("ops_dcnv3.functions.dcnv3_func")

    def control(*args):
        a = [t.cpu() if isinstance(t, torch.Tensor) else t for t in args]
        return f.dcnv3_core_pytorch(*a[:-2], a[-1]).to("mps")

    got = net(x)
    assert state.counts["compiler/llvm_metal"] == sum(settings["depths"])
    with patch.object(f.DCNv3Function, "apply", control):
        ref = net(x)
    assert got.shape == ref.shape == (1, 1000) and got.is_mps
    diff = (got - ref).abs().max().item()

    def ranking(y):
        return y.topk(5).indices.flatten().tolist()

    print(diff, ranking(got), ranking(ref), file=sys.stderr)
    torch.testing.assert_close(got, ref, rtol=5e-4, atol=2e-4)
    assert ranking(got) == ranking(ref)
    times = []
    for _ in range(3):
        torch.mps.synchronize()
        t = time.perf_counter()
        repeat = net(x)
        torch.mps.synchronize()
        times.append(1000 * (time.perf_counter() - t))
        assert torch.equal(got, repeat)
    print(
        json.dumps(
            dict(
                mode=mode,
                params=sum(t.numel() for t in net.parameters()),
                max_error=diff,
                top5=ranking(got),
                logits=got.flatten().tolist(),
                timings_ms=times,
                counts=dict(state.counts),
            )
        )
    )
