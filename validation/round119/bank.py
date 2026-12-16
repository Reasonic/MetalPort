"""Re-use the frozen round 68 protocol, varying only the bank's explicit projection choice."""
from functools import partial
import json
import os
import sys
from unittest.mock import patch

import torch
import metalport
from validation.round98.routed import KEYS,prior

OUT=prior.ROOT/'outputs/round119'


def main(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.set_num_threads(4)
    report=dict(mode=mode,fallback='0',v3_revision=prior.REV,r1_revision=prior.r1.REV)
    with metalport.enable('mps',root=prior.SRC,placement=mode) as ctx:
        m,cfg=prior.upstream()
        cfg.max_seq_len=4097
        m.attn_impl='absorb'
        for case in ('v3','r1','r1_moe'):
            base,x=prior.run_case(m,cfg,case)
            loader=partial(prior.load_expert_block,packed_swiglu=KEYS)
            with patch.object(prior,'load_expert_block',loader):
                packed,y=prior.run_case(m,cfg,case)
            for key in ('ids','hits','misses','peak','reads','evictions','weight_l2'):
                assert base[key]==packed[key]
            err=float((y-x).norm()/x.norm())
            assert err<2e-6 and packed['expert_bytes']<base['expert_bytes']*.251
            report[case]=dict(expanded=base,packed=packed,paired_l2=err)
            print(mode,case,base['median_ms'],packed['median_ms'],err,flush=True)
        report['calls']=dict(ctx.counts)
    (OUT/f'bank-{mode}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
