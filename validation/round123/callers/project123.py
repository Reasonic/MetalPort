from pathlib import Path
from torch.utils.cpp_extension import load

root=Path(__file__).parent
ops=load('features123',[str(root/'bind.cpp'),str(root/'project.cu')],
         extra_cuda_cflags=['-DGAIN=0.125f','-DTHREADS=128'])
