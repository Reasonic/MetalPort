import hashlib
import json
import re
import torch
from control import ROOT,OUT,LOCK


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round34/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round35/before')
    assert re.search(r'Ran 218 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=218,pins=LOCK)
    for fmt in ('awq','gptq','marlin'):
        report[fmt]={}
        for mode in ('cpu','source','dynamic'):
            if fmt=='marlin' and mode=='cpu':
                continue
            key=f'{mode}-{fmt}'
            row=read(OUT/(key+'.json'))
            assert row['fallback']=='0' and row['device']==('cpu' if mode=='cpu' else 'mps')
            if fmt=='marlin':
                assert row['calls']['int4/marlin']==6 and len(row['cases'])==2
                assert all(t['exact'] and max(t['errors'])<2e-5 for t in row['cases'])
            else:
                y=torch.load(OUT/(key+'.pt'),map_location='cpu',weights_only=True)
                assert y.shape==(2,8,151936) and y.isfinite().all()
                if mode=='cpu':
                    cpu=y
                else:
                    assert row['exact_matrices']==168
                    row['matching_tokens']=int((y.argmax(-1)==cpu.argmax(-1)).sum())
                    row['relative_l2']=float((y-cpu).norm()/cpu.norm())
                    row['max_abs']=float((y-cpu).abs().max())
                    print(key,row['matching_tokens'],row['relative_l2'],row['unpack_s'],
                          [t['median_ms'] for t in row['rows']])
                    assert row['matching_tokens']==16 and row['relative_l2']<1e-4
            report[fmt][mode]=row
    (ROOT/'evidence/round35/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
