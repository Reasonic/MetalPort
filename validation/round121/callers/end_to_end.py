"""Plain input for metalport run. No MetalPort imports or device branches."""
from pathlib import Path
import numpy as np
import torch

import cupy121
import extension121
import flex121
import triton121

root=Path(__file__).parent
code=(root/'lookup.cu').read_text()+'\n'+(root/'prefix.cu').read_text()
x=torch.linspace(-1.,1.,128,device='cuda').reshape(8,16)
y=extension121.ops.pipeline(x,.125,2)
z,total=triton121.run(x,y,3)
picked,scan=cupy121.invoke(code,z.flatten(),np.arange(127,-1,-1,dtype=np.int32))
ref=z.cpu().flatten().flip(0)
np.testing.assert_array_equal(picked,ref.numpy())
np.testing.assert_allclose(scan,ref.view(-1,64).cumsum(1).flatten().numpy(),atol=1e-5,rtol=1e-5)
q=z.view(1,1,8,16)
o=flex121.run(q,q,q)
s=q.cpu()@q.cpu().transpose(-2,-1)/4
idx=torch.arange(8)
gold=(3.5*torch.tanh(s/3.5)-.013*abs(idx[:,None]-idx)).softmax(-1)@q.cpu()
torch.testing.assert_close(o.cpu(),gold,atol=1e-6,rtol=1e-5)
print("End-to-end output verified",tuple(o.shape))
