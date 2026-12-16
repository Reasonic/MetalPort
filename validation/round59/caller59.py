import torch
from metalport.sharding import GatedMLPShard


def load(path,names):
    return GatedMLPShard(path,names,torch.device('cuda'))


def place(tensor):
    return tensor.cuda()
