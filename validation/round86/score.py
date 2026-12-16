import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round86'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round85/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round86/before')
    assert re.search(r'Ran 339 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=339,before=read(OUT/'before.json'))
    from statistics import median
    assert re.search(r'Ran 339 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round86/unpacked')==report['runtime']
    report['wheel_tests']=339
    assert {k for k,v in report['runtime'].items() if prev['runtime'].get(k)!=v}=={'cuda_binding.py','vector_plan.py','vector.py','row_fusion.py'}
    names=['cascade','pingpong']
    assert report['before']['rejected']==names and report['before']['review']>0
    names+=['alternate','taper']
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
        assert len(r['rows'])==len({(x['kernel'],x['n'],x['offset']) for x in r['rows']})==64
        assert sum(x['latent'] for x in r['rows'])==sum(x['projection'] for x in r['rows'])==8
        assert r['calls']['cuda_subset/phased']==256
        assert r['calls']['cuda_subset/multi_tile']==256 and r['calls']['cuda_subset/metal']==256
        assert r['calls']['triton.pointwise/metal']==r['calls']['cpp_extension/generated']==256
        for case in r['rows']:
            assert case['kernel'] in names and case['exact'] and case['offset'] in (0,3)
            assert case['median_ms']==list(map(median,case['warm_ms']))
            assert all(len(t)==7 and min(t)>0 for t in case['warm_ms'])
        report[mode]=r
    for mode in ('mpsify','TorchDevice'):
        r=read(OUT/(mode+'.json'))
        assert r==dict(stage='import',missing='triton')
        report[mode]=r
    (ROOT/'evidence/round86/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
