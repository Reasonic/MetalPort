import torch
from metalport.sharding import GatedMLPShard


def load(path, layers):
    return GatedMLPShard.load_many(path,layers,torch.device('cuda'))
