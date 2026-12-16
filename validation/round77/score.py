import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round77'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round76/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round77/before')
    assert re.search(r'Ran 322 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=322,before=read(OUT/'legacy-before.json'))
    from statistics import median
    assert re.search(r'Ran 322 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round77/unpacked')==report['runtime']
    report['wheel_tests']=322
    assert {k for k,v in report['runtime'].items() if prev['runtime'].get(k)!=v}=={'placement.py','compat.py'}
    assert report['before']['outcomes']==[['mps',False],'runtime_error']
    report['isolated-before']=read(OUT/'isolated-before.json')
    assert report['isolated-before']['outcomes']==[['cpu',True],'runtime_error']
    for mode in ('source','dynamic'):
        legacy=read(OUT/('legacy-'+mode+'.json'))
        assert legacy==dict(mode=mode,torch='2.9.1',outcomes=['unsupported','unsupported'])
        report['legacy-'+mode]=legacy
        r=read(OUT/('isolated-'+mode+'.json'))
        assert r['mode']==mode and r['torch']=='2.14.0' and r['fallback']=='0' and r['device']=='mps'
        assert len(r['rows'])==6 and r['calls']['memory/pinned']==12 and r['calls']['tensor.cuda']==48
        for row in r['rows']:
            assert row['pinned'] and row['exact']
            assert row['median_ms']==list(map(median,row['warm_ms']))
            assert all(len(t)==7 and min(t)>0 for t in row['warm_ms'])
        report['isolated-'+mode]=r
    (ROOT/'evidence/round77/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
