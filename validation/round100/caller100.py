import torch
from metalport.sharding import PipelineStage


def load(path,keys):
    return PipelineStage(path,keys,torch.device('cuda'))
