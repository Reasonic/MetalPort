from pathlib import Path
import torch
from torch.utils.cpp_extension import load

cache=Path(__file__).resolve().parents[3]/'.cache'
load(name='paired_example',sources=[str(cache/'round99/muladd.cpp'),str(cache/'round98/muladd.cu')],
     is_python_module=False,verbose=False)


def run(x,y,c,out):
    a=torch.ops.extension_cpp.mymuladd(x,y,c)
    b=torch.ops.extension_cpp.mymul(x,y)
    assert torch.ops.extension_cpp.myadd_out(x,y,out) is None
    return a,b,out
