"""Fixed CUDA-targeted training workload for both placement policies."""
import torch
import torch.nn.functional as F


def forward(features,grid,w,b,mixed):
    warped=F.grid_sample(features,grid,padding_mode='border',align_corners=True)
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=mixed):
        return F.linear(warped.permute(0,2,3,1),w,b)


def transfer(t):
    return t.cuda()
