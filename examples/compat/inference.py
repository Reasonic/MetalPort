"""Run an inference smoke test and compare against explicit attention."""
import argparse
import torch
from network import TinyAttention

parser = argparse.ArgumentParser()
parser.add_argument("--tokens", type=int, default=16)
args = parser.parse_args()
torch.manual_seed(108)
model = TinyAttention().eval().cuda()
x = torch.randn(1, args.tokens, 64).to("cuda:0")
out = model(x)
torch.cuda.synchronize()

# Independent CPU calculation with the same weights and sequence.
q,k,v = model.cpu().project(x.cpu()).view(1,args.tokens,3,2,32).unbind(2)
q,k,v = (a.transpose(1,2) for a in (q,k,v))
mask = torch.ones(args.tokens,args.tokens,dtype=torch.bool).triu(1)
scores = ((q @ k.transpose(-2,-1)) / 32**0.5).masked_fill(mask,-torch.inf)
ref = (scores.softmax(-1) @ v).transpose(1,2).reshape(out.shape)
torch.testing.assert_close(out.cpu(),ref,atol=2e-4,rtol=2e-4)
print(f"{out.device} output {list(out.shape)} agrees with explicit attention")
