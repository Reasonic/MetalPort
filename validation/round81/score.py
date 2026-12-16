import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round81'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round80/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round81/before')
    assert re.search(r'Ran 328 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=328,before=read(OUT/'before.json'))
    from statistics import median
    assert re.search(r'Ran 328 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round81/unpacked')==report['runtime']
    report['wheel_tests']=328
    assert {k for k,v in report['runtime'].items() if prev['runtime'].get(k)!=v}=={
        'padding.py','compat.py','placement.py'}
    for mode in ('before','source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
        assert len(r['rows'])==len({(x['dtype'],x['n'],tuple(x['padding']),x['api']) for x in r['rows']})==60
        if mode=='before':
            assert sum(bool(x['mismatches']) for x in r['rows'])==42
        else:
            assert r['calls']['pad/constant_vector']==360
            for row in r['rows']:
                assert row['mismatches']==0 and len(row['warm_ms'])==5 and min(row['warm_ms'])>0
                assert row['median_ms']==median(row['warm_ms'])
        report[mode]=r
    (ROOT/'evidence/round81/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
