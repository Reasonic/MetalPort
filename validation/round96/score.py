import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round96'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round95/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round96/before')
    assert re.search(r'Ran 370 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=370,before=read(OUT/'before.json'))
    from statistics import median
    assert re.search(r'Ran 370 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round96/unpacked')==report['runtime']
    report['wheel_tests']=370
    assert {k for k,v in report['runtime'].items() if prev['runtime'].get(k)!=v}=={'vector_plan.py','vector.py'}
    assert set(prev['runtime'])==set(report['runtime']) and report['before']['review']>0
    observations=[]
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['device']=='mps' and r['fallback']=='0' and r['mode']==mode and r['rejected']==6
        assert r['calls']=={'triton.pointwise/metal':1536}
        assert len(r['rows'])==len({(x['n'],x['kernel'],x['offset'],x['stop'],x['flag'],x['decay']) for x in r['rows']})==192
        assert all(sum(x['tag']==tag for x in r['rows'])==24 for tag in ('wan','hunyuan'))
        for x in r['rows']:
            assert (x['kernel'],x['stop']) in {('relax',3),('relax',12),('zigzag',7),('zigzag',16)}
            assert type(x['flag']) is bool
            assert type(x['decay']) is bool if x['kernel']=='relax' else x['decay'] is None
            assert x['offset'] in (0,3) and x['exact'] and len(x['warm_ms'])==2
            assert x['median_ms']==list(map(median,x['warm_ms'])) and all(len(t)==7 and min(t)>0 for t in x['warm_ms'])
            observations.append((x['tag'],x['median_ms'][0]/x['median_ms'][1]))
        report[mode]=r
    report['ratios']={}
    for name in ('all','wan','hunyuan','synthetic'):
        v=[ratio for tag,ratio in observations if name in ('all',tag)]
        report['ratios'][name]=dict(cases=len(v),faster=sum(x>1 for x in v),median=median(v),lowest=min(v),highest=max(v))
    for mode in ('mpsify','TorchDevice'):
        r=read(OUT/(mode+'.json'))
        assert r==dict(stage='import',missing='triton')
        report[mode]=r
    (ROOT/'evidence/round96/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['ratios'])


if __name__=='__main__':
    main()
