import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round97'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round96/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round97/before')
    assert re.search(r'Ran 373 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=373,before=read(OUT/'before.json'))
    from statistics import median
    assert re.search(r'Ran 373 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round97/unpacked')==report['runtime']
    report['wheel_tests']=373
    assert {k for k,v in report['runtime'].items() if prev['runtime'].get(k)!=v}=={'cuda_binding.py','cupy_plan.py','cupy_ops.py','cuda_subset.py'}
    names=['residual','shrink','plane']
    assert report['before']['rejected']==names
    assert set(prev['runtime'])==set(report['runtime'])
    ratios=[[],[],[]]
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
        assert len(r['rows'])==len({(x['kernel'],tuple(x['shape']),x['offset'],x['gain'],x['limit']) for x in r['rows']})==96
        assert all(sum(x['tag']==tag for x in r['rows'])==12 for tag in ('wan','hunyuan'))
        assert 0<r['review']<report['before']['review']
        assert r['calls']=={'cuda_subset/metal':1728,'cpp_extension/generated':1152,
                            'cuda_subset/grid_stride':576,'cuda_subset/plane':576,'cpp_extension/dim3':384}
        for case in r['rows']:
            assert (case['gain'],case['limit']) in ((.125,.25),(-.5,.75))
            assert case['kernel'] in names and case['exact'] and case['offset'] in (0,3)
            assert case['median_ms']==list(map(median,case['warm_ms']))
            assert len(case['warm_ms'])==4 and all(len(t)==5 and min(t)>0 for t in case['warm_ms'])
            for j,v in enumerate(ratios):
                v.append(case['median_ms'][0]/case['median_ms'][j+1])
        report[mode]=r
    report['ratios']={key:dict(faster=sum(x>1 for x in v),median=median(v),lowest=min(v),highest=max(v))
                      for key,v in zip(('raw','inline','multi'),ratios)}
    print(report["ratios"])
    for mode in ('mpsify','TorchDevice'):
        r=read(OUT/(mode+'.json'))
        assert r==dict(stage='import',missing='cupy')
        report[mode]=r
    (ROOT/'evidence/round97/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
