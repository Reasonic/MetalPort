"""MMCV-style tensor detection operators backed by torchvision."""
import math
from pathlib import Path
from functools import lru_cache
import torch
from torch import nn
from torch.nn.modules.utils import _pair

from .runtime import Unsupported, check_inference, record
from .spatial import _base


@lru_cache(maxsize=1)
def _shader():
    return torch.mps.compile_shader(Path(__file__).with_suffix('.metal').read_text())


def _inputs(name, x, y):
    check_inference(name, x)
    if (x.device.type not in ('cpu', 'mps') or x.device != y.device or
            x.dtype != torch.float32 or y.dtype != x.dtype or
            x.layout != torch.strided or y.layout != torch.strided or
            max(x.numel(), y.numel()) >= 2**31):
        raise Unsupported("Expected same-device strided FP32 tensors")


def roi_align(input, rois, output_size, spatial_scale=1., sampling_ratio=0, pool_mode='avg', aligned=True):
    from torchvision.ops import roi_align as align
    _inputs('roi_align', input, rois)
    size = _pair(output_size)
    if (input.ndim != 4 or min(input.shape) <= 0 or rois.ndim != 2 or rois.size(1) != 5
            or len(size) != 2 or any(type(k) is not int or k <= 0 for k in size)
            or not math.isfinite(spatial_scale) or spatial_scale <= 0 or type(sampling_ratio) is not int
            or sampling_ratio < 0 or pool_mode != 'avg' or type(aligned) is not bool
            or rois.size(0)*input.size(1)*math.prod(size) >= 2**31):
        raise Unsupported("Expected NCHW features, Kx5 regions and average ROI alignment")
    if not len(rois):
        return input.new_empty((0, input.size(1), *size))
    # Validate indices before native code reads the batch. This scalar check synchronizes.
    batch = rois[:, 0]
    coords = rois[:, 1:]*spatial_scale
    ok = (rois.isfinite().all() & (batch == batch.floor()).all() & (batch >= 0).all()
          & (batch < input.size(0)).all() & (coords[:, 2:] >= coords[:, :2]).all()
          & (coords.abs() < 2**24).all())
    if not ok.item():
        raise ValueError("Invalid ROI batch or coordinates")
    samples = sampling_ratio**2 if sampling_ratio else (
        ((coords[:, 2:]-coords[:, :2])/coords.new_tensor([size[1], size[0]])).ceil().clamp_min(1).prod(1).max().item())
    if samples > 65536:
        raise Unsupported("ROI sampling grid exceeds the per-bin limit")
    if input.is_mps and max(input.shape[-2:]) < 2**24 and max(size) < 2**24:
        out = input.new_empty(len(rois), input.size(1), *size)
        _shader().roi_avg(out, _base(input), _base(rois), *input.shape[1:], *size, float(spatial_scale),
                          sampling_ratio, int(aligned), threads=out.numel())
        record('roi_align/metal')
        return out
    out = align(_base(input), _base(rois), size, spatial_scale, sampling_ratio, aligned)
    record('roi_align/torchvision')
    return out


class RoIAlign(nn.Module):
    def __init__(self, output_size, spatial_scale=1., sampling_ratio=0, pool_mode='avg',
                 aligned=True, use_torchvision=False):
        super().__init__()
        self.output_size = _pair(output_size)
        self.spatial_scale, self.sampling_ratio = float(spatial_scale), sampling_ratio
        self.pool_mode, self.aligned, self.use_torchvision = pool_mode, aligned, use_torchvision

    def forward(self, x, rois):
        return roi_align(x, rois, self.output_size, self.spatial_scale, self.sampling_ratio,
                         self.pool_mode, self.aligned)


def nms(boxes, scores, iou_threshold, offset=0, score_threshold=0, max_num=-1):
    from torchvision.ops import nms as suppress
    _inputs('nms', boxes, scores)
    if (boxes.ndim != 2 or boxes.size(1) != 4 or scores.shape != (len(boxes),) or offset not in (0, 1)
            or not 0 <= iou_threshold <= 1 or type(max_num) is not int or not math.isfinite(score_threshold)):
        raise Unsupported("Expected Nx4 boxes, N scores and valid axis-aligned NMS parameters")
    ids = torch.arange(len(boxes), device=boxes.device)
    if score_threshold > 0:
        ids = ids[scores > score_threshold]
    if len(ids):
        b = _base(boxes[ids])
        if offset:
            b[:, 2:] += 1
        ids = ids[suppress(b, _base(scores[ids]), float(iou_threshold))]
    if max_num > 0:
        ids = ids[:max_num]
    record('nms/torchvision')
    return torch.cat((boxes[ids],scores[ids,None]), dim=1), ids


def batched_nms(boxes, scores, idxs, nms_cfg, class_agnostic=False):
    _inputs('batched_nms', boxes, scores)
    if (boxes.ndim != 2 or boxes.size(1) != 4 or scores.shape != (len(boxes),) or
            idxs.shape != scores.shape or idxs.dtype not in (torch.int32,torch.int64) or idxs.device != boxes.device):
        raise Unsupported("Expected axis-aligned boxes with one integer label each")
    if nms_cfg is None:
        ids = scores.argsort(descending=True, stable=True)
    else:
        cfg = dict(nms_cfg)
        if cfg.pop('type','nms') != 'nms' or 'iou_threshold' not in cfg or set(cfg)-{
                'class_agnostic','iou_threshold','offset','score_threshold','max_num','split_thr'}:
            raise Unsupported("Only ordinary axis-aligned NMS is supported")
        cfg.pop('split_thr', None)
        if cfg.pop('class_agnostic', class_agnostic) or not len(boxes):
            return nms(boxes, scores, **cfg)
        # Separate classes avoid rounding errors from shifting coordinates by large labels.
        keep = []
        for label in idxs.unique():
            group = torch.where(idxs == label)[0]
            keep.append(group[nms(boxes[group], scores[group], **cfg)[1]])
        ids = torch.cat(keep).sort().values
        ids = ids[scores[ids].argsort(descending=True, stable=True)]
        if cfg.get('max_num', -1) > 0:
            ids = ids[:cfg['max_num']]
    return torch.cat((boxes[ids], scores[ids,None]), dim=1), ids
