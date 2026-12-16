import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round84'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round83/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round84/before')
    assert re.search(r'Ran 331 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=read(ROOT/'evidence/round82/results.json')['host'],tests=331,before=read(OUT/'before.json'))
    from statistics import median
    assert re.search(r'Ran 331 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round84/unpacked')==report['runtime']
    report['wheel_tests']=331
    assert {k for k,v in report['runtime'].items() if prev['runtime'].get(k)!=v}=={
        'compat.py','placement.py','gguf_blocks.py','gguf_blocks.metal'}
    report['manifest']=read(OUT/'manifest.json')
    assert set(report['manifest'])=={'q','k','v','ff'}
    for tag,row in report['manifest'].items():
        assert (row['rows'],row['width'])==(64,2048)
        for ext,key in (('.ggufpart','packed'),('.raw','reference')):
            raw=(ROOT/'.cache/round84'/(tag+ext)).read_bytes()
            assert len(raw)==row[key]['length'] and hashlib.sha256(raw).hexdigest()==row[key]['sha256']
    for mode in ('before','source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
        assert r.pop('files')==report['manifest']
        if mode=='before':
            assert not any(k.startswith('gguf/') for k in r['calls'])
        else:
            assert r['calls']['gguf/Q5_K']==33 and r['calls']['gguf/Q4_K']==11
        assert [row['tag'] for row in r['rows']]==['q','k','v','ff']
        for row in r['rows']:
            assert row['exact'] and row['vs_gguf']<.002
            assert 0<row['vs_original']<.1 and 0<row['projection_vs_original']<.1
            assert all(len(t)==9 and min(t)>0 for t in row['warm_ms'])
            assert row['median_ms']==list(map(median,row['warm_ms']))
        report[mode]=r
    (ROOT/'evidence/round84/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
