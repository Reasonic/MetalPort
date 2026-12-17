"""YOLOv8n FP32 inference, following the PyTorch row in Ultralytics 8.2.48."""

from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
import zipfile
import torch

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/v022/yolo"
OUT = ROOT / "outputs/v022"
FILES = {
    "yolov8n.pt": "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
    "coco128.zip": "61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e",
}
os.environ.update(
    YOLO_OFFLINE="true",
    YOLO_AUTOINSTALL="false",
    YOLO_CONFIG_DIR=str(CACHE / "cfg"),
    MPLCONFIGDIR=str(CACHE / "mpl"),
)
sys.path.insert(0, str(CACHE / "deps"))


def prepare():
    from ultralytics import __version__
    from ultralytics.cfg import get_cfg
    from ultralytics.data import build_yolo_dataset
    from ultralytics.nn.modules import Conv, Concat, SPPF, C2f, DFL, Bottleneck, Detect
    from ultralytics.nn.tasks import DetectionModel
    from torch import nn

    if __version__ != "8.2.48":
        raise ValueError(__version__)
    for f, expected in FILES.items():
        if hashlib.sha256((CACHE / f).read_bytes()).hexdigest() != expected:
            raise ValueError(f)
    with zipfile.ZipFile(CACHE / "coco128.zip") as z:
        for f in z.namelist():
            if f.startswith(
                ("coco128/images/train2017/", "coco128/labels/train2017/")
            ) and f.endswith((".jpg", ".txt")):
                if not (CACHE / f).exists():
                    z.extract(f, CACHE)
    allowed = [
        nn.Upsample,
        nn.SiLU,
        nn.BatchNorm2d,
        nn.ModuleList,
        nn.Conv2d,
        nn.Sequential,
        nn.MaxPool2d,
        Conv,
        Concat,
        SPPF,
        C2f,
        DFL,
        Bottleneck,
        Detect,
        DetectionModel,
        set,
    ]
    with torch.serialization.safe_globals(allowed):
        model = (
            torch.load(CACHE / "yolov8n.pt", weights_only=True, map_location="cpu")["model"]
            .float()
            .eval()
        )
    cfg = get_cfg(
        overrides=dict(
            task="detect", mode="val", imgsz=640, batch=1, rect=True, half=False, workers=0
        )
    )
    dataset = build_yolo_dataset(
        cfg,
        str(CACHE / "coco128/images/train2017"),
        1,
        dict(names=model.names, nc=80),
        mode="val",
        stride=32,
    )
    if len(dataset) != 128:
        raise ValueError("Expected all COCO128 images")
    return model, dataset


@torch.inference_mode()
def main(mode, trial):
    assert os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    torch.set_num_threads(1)
    sync = torch.mps.synchronize
    model, dataset = prepare()
    from ultralytics.nn.autobackend import AutoBackend

    with ExitStack() as stack:
        if mode == "metalport":
            import metalport

            stack.enter_context(metalport.enable("mps"))
        elif mode != "native":
            assert mode in ("mpsify", "TorchDevice")
            import importlib

            sys.path.insert(0, str(ROOT / ".cache/compare" / mode))
            importlib.import_module(mode)
        move = (lambda x: x.to("mps")) if mode == "native" else (lambda x: x.cuda())
        net = AutoBackend(
            weights=move(model), device=torch.device("mps"), fp16=False, fuse=True, verbose=False
        ).eval()
        assert all(p.is_mps and p.dtype == torch.float32 for p in net.parameters())
        net(torch.zeros(1, 3, 640, 640, device="mps"))
        sync()
        passes = []
        for stage in ("first", "repeat"):
            out = hashlib.sha256()
            shapes = Counter()
            ms = []
            for i in range(len(dataset)):
                x = move(dataset[i]["img"].unsqueeze(0)).float() / 255
                assert x.is_mps
                shapes[str(tuple(x.shape[-2:]))] += 1
                sync()
                start = time.perf_counter_ns()
                y = net(x, augment=False)
                sync()
                ms.append((time.perf_counter_ns() - start) / 1e6)
                pred = y[0]
                assert pred.is_mps and pred.isfinite().all() and pred.shape[:2] == (1, 84)
                out.update(pred.cpu().contiguous().numpy().tobytes())
            passes.append(
                dict(
                    stage=stage,
                    ms=ms,
                    shapes=dict(shapes),
                    mean_ms=statistics.mean(ms),
                    sha256=out.hexdigest(),
                )
            )
    assert passes[0]["sha256"] == passes[1]["sha256"]
    data = dict(mode=mode, trial=trial, inputs=FILES, passes=passes)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / f"yolo-{trial}-{mode}.json").write_text(json.dumps(data, indent=2) + "\n")
    print(mode, trial, [p["mean_ms"] for p in passes], passes[0]["sha256"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
