import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round56'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round55/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round56/before')
    assert re.search(r'Ran 267 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=267,before=read(OUT/'before.json'))
    assert report['before']['review']>0
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['device']=='mps' and r['fallback']=='0' and r['mode']==mode
        assert len(r['rows'])==12 and r['calls']['flashinfer/prefill']==120 and r['calls']['flashinfer/packbits']==12
        for row in r['rows']:
            m,n=row['shape']
            assert row['bytes']==(m*n+7)//8 and row['exact']
            assert row['relative_l2']<{'torch.float32':2e-5,'torch.float16':.003,'torch.bfloat16':.02}[row['dtype']]
            assert all(len(t)==4 for t in row['warm_ms'])
        report[mode]=r
    (ROOT/'evidence/round56/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
