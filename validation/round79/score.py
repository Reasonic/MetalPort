import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round79'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round78/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round79/before')
    assert re.search(r'Ran 326 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=326,before=read(OUT/'before.json'))
    from statistics import median
    assert re.search(r'Ran 326 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round79/unpacked')==report['runtime']
    report['wheel_tests']=326
    assert {k for k,v in report['runtime'].items() if prev['runtime'].get(k)!=v}=={'cuda_subset.py','cuda_launch.py'}
    names=['neighbors','blend','qualified']
    assert report['before']['rejected']==names
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
        assert len(r['rows'])==len({(x['kernel'],x['n'],x['offset']) for x in r['rows']})==42
        assert sum(x['latent'] for x in r['rows'])==6
        assert r['calls']['cuda_subset/multi_tile']==224 and r['calls']['cuda_subset/metal']==336
        for case in r['rows']:
            assert case['kernel'] in names and case['exact'] and case['offset'] in (0,3)
            assert case['median_ms']==list(map(median,case['warm_ms']))
            assert all(len(t)==7 and min(t)>0 for t in case['warm_ms'])
        report[mode]=r
    for mode in ('mpsify','TorchDevice'):
        r=read(OUT/(mode+'.json'))
        assert r==dict(stage='import',missing='cupy')
        report[mode]=r
    (ROOT/'evidence/round79/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
