import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round90'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round89/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round90/before')
    assert re.search(r'Ran 350 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=350,before=read(OUT/'before.json'))
    from statistics import median
    assert re.search(r'Ran 350 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round90/unpacked')==report['runtime']
    report['wheel_tests']=350
    assert {k for k,v in report['runtime'].items() if prev['runtime'].get(k)!=v}=={'cuda_subset.py'}
    names=['residual','shrink','plane']
    assert report['before']['rejected']==names
    assert set(prev['runtime'])==set(report['runtime'])
    ratios=[[],[]]
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
        assert len(r['rows'])==len({(x['kernel'],tuple(x['shape']),x['offset']) for x in r['rows']})==48
        assert all(sum(x['tag']==tag for x in r['rows'])==6 for tag in ('wan','hunyuan'))
        assert 0<r['review']<report['before']['review']
        assert r['calls']=={'cuda_subset/metal':960,'cpp_extension/generated':480,
                            'cuda_subset/grid_stride':320,'cuda_subset/plane':320,'cpp_extension/dim3':160}
        for case in r['rows']:
            assert case['kernel'] in names and case['exact'] and case['offset'] in (0,3)
            assert case['median_ms']==list(map(median,case['warm_ms']))
            assert len(case['warm_ms'])==3 and all(len(t)==9 and min(t)>0 for t in case['warm_ms'])
            for j,v in enumerate(ratios):
                v.append(case['median_ms'][0]/case['median_ms'][j+1])
        report[mode]=r
    report['ratios']={key:dict(faster=sum(x>1 for x in v),median=median(v),lowest=min(v),highest=max(v))
                      for key,v in zip(('raw','inline'),ratios)}
    for mode in ('mpsify','TorchDevice'):
        r=read(OUT/(mode+'.json'))
        assert r==dict(stage='import',missing='cupy')
        report[mode]=r
    (ROOT/'evidence/round90/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
