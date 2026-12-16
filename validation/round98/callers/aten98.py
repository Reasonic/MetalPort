import torch


def run(a,b,c,out):
    x=torch.ops.extension_cpp.mymuladd(a,b,c)
    y=torch.ops.extension_cpp.mymul(a,b)
    assert torch.ops.extension_cpp.myadd_out(a,b,out) is None
    return x,y,out
