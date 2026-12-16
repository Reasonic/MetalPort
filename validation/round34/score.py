from pathlib import Path
import json
import hashlib
import re
import torch
from reference import ROOT,B

OUT=ROOT/'outputs/round34'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round33/results.json')
    assert prev['runtime']==runtime(B/'before')
    assert re.search(r'Ran 216 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=216,cpu=read(OUT/'cpu.json'))
    cpu=torch.load(OUT/'cpu.pt',weights_only=True,map_location='cpu')
    source=None
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['device']=='mps' and r['fallback']=='0'
        assert r['calls']['bnb/unpack4']==96 and r['calls']['bnb/int8_emulated']==720
        data=torch.load(OUT/(mode+'.pt'),weights_only=True,map_location='cpu')
        for k,y in data.items():
            if source is not None:
                assert torch.equal(source[k],y)
            row=r['cases'][k]
            if k!='fp32':
                assert row['file_sha256']==report['cpu']['cases'][k]['file_sha256']
            assert row['projection_calls']==576 and y.isfinite().all() and y.shape==(2,12,65)
            row['same_cpu_tokens']=int((y.argmax(-1)==cpu[k].argmax(-1)).sum())
            row['same_fp32_tokens']=int((y.argmax(-1)==data['fp32'].argmax(-1)).sum())
            row['relative_l2_vs_cpu']=float((y-cpu[k]).norm()/cpu[k].norm())
            row['max_abs_vs_cpu']=float((y-cpu[k]).abs().max())
            assert row['same_cpu_tokens']==24 and row['relative_l2_vs_cpu']<(.01 if k=='int8' else 1e-5)
        source=data
        r['int8_indexed_vs_masked']=read(OUT/f'bench-{mode}.json')
        assert all(len(row)==10 for row in r['int8_indexed_vs_masked']['ms'])
        report[mode]=r
    (ROOT/'evidence/round34/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
