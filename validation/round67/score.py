import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round67'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round66/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round67/before')
    assert re.search(r'Ran 293 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=293,before=read(OUT/'before.json'))
    from statistics import median
    assert re.search(r'Ran 293 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round67/unpacked')==report['runtime']
    report['wheel_tests']=293
    assert set(report['before']['rejected'])=={'stream','lifetime'} and report['before']['review']>0
    for mode in ('source','dynamic'):
        for prefix in ('','transfer-'):
            r=read(OUT/(prefix+mode+'.json'))
            assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
            if prefix:
                assert r['calls']['stream/retain']==r['calls']['to']==56
                assert {(v['model'],v['nonblocking']) for v in r['rows']}=={
                    (m,b) for m in ('fastwan','qwen') for b in (False,True)}
                assert all(v['exact'] for v in r['rows'])
            else:
                assert r['exit_drained'] and r['calls']['stream/retain']==55
                assert r['calls']['event/wait']==r['calls']['stream/default_context']==27
                assert [v['width'] for v in r['rows']]==[64,512,2048]
            for row in r['rows']:
                assert row['relative_l2']<1e-4
                assert len(row['warm_ms'])==2 and all(len(t)==(6 if prefix else 8) and min(t)>0 for t in row['warm_ms'])
                assert row['median_ms']==list(map(median,row['warm_ms']))
            report[prefix+mode]=r
    for mode in ('mpsify','TorchDevice'):
        r=read(OUT/(mode+'.json'))
        assert r['adapter']==mode and r['stage'] in ('context','completion','numeric_pass')
        report[mode]=r
    (ROOT/'evidence/round67/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
