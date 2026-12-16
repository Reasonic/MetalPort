import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round76'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round75/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round76/before')
    assert re.search(r'Ran 320 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=320,before=read(OUT/'before.json'))
    from statistics import median
    assert re.search(r'Ran 320 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round76/unpacked')==report['runtime']
    report['wheel_tests']=320
    assert report['before']==dict(rejected=True)
    assert {k for k,v in report['runtime'].items() if prev['runtime'].get(k)!=v}=={'events.py'}
    for prefix,version in [('', '2.9.1'),('isolated-','2.14.0')]:
        for mode in ('source','dynamic'):
            key=prefix+mode
            r=read(OUT/(key+'.json'))
            assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0' and r['torch']==version
            assert r['calls']=={'event/mps':48,'event/timing':24,'event/timing_cached':120}
            assert [row['count'] for row in r['rows']]==[1,8,32]
            for row in r['rows']:
                assert len(row['warm'])==7
                assert row['median']==[[median(p[j][k] for p in row['warm']) for k in range(2)] for j in range(2)]
                for pair in [row['first'],*row['warm']]:
                    assert len(pair)==2 and all(0<t<=1.05*wall for t,wall in pair)
            report[key]=r
    (ROOT/'evidence/round76/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
