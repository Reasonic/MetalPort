"""Load the pinned, unedited nGPT file through MetalPort's project import hook."""
from contextlib import redirect_stdout
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch
import metalport
from metalport.runtime import Adapter, session


def explicit(q, k, v, scale, causal):
    a,b,c = (t.transpose(1,2).float() for t in (q,k,v))
    scores = (a @ b.transpose(-1,-2)) * scale
    if causal:
        scores.masked_fill_(torch.ones_like(scores,dtype=torch.bool).triu(1),-torch.inf)
    return (scores.softmax(-1) @ c).transpose(1,2).to(q.dtype).contiguous()


def check():
    path = Path(__file__).resolve().parent/".cache/sources/ngpt.py"
    expected = "e59107d7f0f80f05f7ef91e6cd8ca7fa42d54f057dd34224d5f1d7116f6ebba2"
    if sha256(path.read_bytes()).hexdigest()!=expected or "ngpt" in sys.modules:
        raise ValueError("Expected the pinned nGPT source in a fresh process")
    torch.set_num_threads(1)
    torch.manual_seed(108)
    sys.path.insert(0,str(path.parent))
    try:
        with metalport.enable("cpu",root=path.parent) as run:
            import ngpt
            assert Path(ngpt.__file__).resolve()==path
            cfg = ngpt.GPTConfig(n_layer=3,n_head=4,n_embd=256,base_scale=1/16,
                                 vocab_size=1024,use_nGPT=1,block_size=512)
            net = ngpt.GPT(cfg).eval().float().cuda()
            tokens = torch.randint(0,1024,(1,512),device="cuda:0")
            y = net(tokens)[0]
            with session("cpu", {"flash_attn_func":Adapter("explicit",explicit)}):
                ref = net(tokens)[0]
            error = float((ref-y).norm()/ref.norm())
            assert error<0.01 and torch.isfinite(y).all()
            assert run.counts["flash_attn_func/sdpa"]==3
            assert sha256(path.read_bytes()).hexdigest()==expected
            return dict(torch=torch.__version__,device=run.device,seed=108,source_sha256=expected,
                        parameters=sum(p.numel() for p in net.parameters()),random_weights=True,
                        tokens=512,output=list(y.shape),relative_l2=error,
                        top_token_agrees=bool(y.argmax()==ref.argmax()),calls=dict(run.counts),
                        sources=run.files)
    finally:
        sys.path.pop(0)


if __name__=="__main__":
    with redirect_stdout(sys.stderr):
        result=check()
    print(json.dumps(result,indent=2,allow_nan=False))
