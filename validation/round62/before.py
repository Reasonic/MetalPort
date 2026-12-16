"""Show the old loader's silent unscaled conversion and cache limitation."""
import json
from pathlib import Path
import metalport
import torch
from metalport.diffusion import load_block
from metalport.runtime import Unsupported
from data import BASE,OUT,SRC,attention,headers,upstream

assert Path(metalport.__file__).resolve().parent==BASE/'before/metalport'
with metalport.enable('cpu',root=SRC,placement='source'):
    state,_=attention(headers())
    m,config=upstream()
    with torch.device('meta'):
        template=m.MLA(config).eval()
    layer=load_block(template.wq_a,state.__getitem__,'wq_a.','cpu',torch.float32)
    raw=state['wq_a.weight'].float()
    assert torch.equal(layer.weight,raw)
    scale=state['wq_a.weight_scale_inv'].repeat_interleave(128,0).repeat_interleave(128,1)
    ref=raw*scale
    error=float((layer.weight-ref).norm()/ref.norm())
    assert error>1
    try:
        load_block(template,state.__getitem__,'','cpu',torch.float32)
    except Unsupported as exc:
        msg=str(exc)
        assert 'buffers' in msg
    else:
        raise AssertionError('unexpected cache initialization')
    (OUT/'before.json').write_text(json.dumps(dict(unscaled_relative_l2=error,cache=msg),indent=2)+'\n')
