"""Validation harness adapting torchvision's arguments to MMCV's public signatures."""
from mmcv.ops import roi_align, batched_nms


def pool(input, rois, output_size, spatial_scale, sampling_ratio):
    return roi_align(input,rois,output_size,spatial_scale,sampling_ratio,'avg',False)


def suppress(boxes,scores,idxs,iou_threshold):
    return batched_nms(boxes,scores,idxs,dict(type='nms',iou_threshold=iou_threshold))[1]


def forward(model,image):
    return model.cuda()([image.cuda()])[0]


def place(model):
    return model.cuda()
