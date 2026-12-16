import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round72'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round71/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round72/before')
    assert re.search(r'Ran 315 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=315,before=read(OUT/'before.json'))
    from statistics import median
    assert report['before']['review']>0 and re.search(r'Ran 315 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round72/unpacked')==report['runtime']
    report['wheel_tests']=315
    assert {k for k,v in report['runtime'].items() if prev['runtime'].get(k)!=v}=={
        'rms_plan.py','row_rms.py','row_rms.metal','vector.py','vector_plan.py'}
    base=read(ROOT/'evidence/round52/results.json')['qwen-source']
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        g=read(OUT/('generate-'+mode+'.json'))
        for case in (r,g):
            assert case['source']==report['before']['source']
            assert case['device']=='mps' and case['mode']==mode and case['fallback']=='0'
        assert r['calls']['triton.rms/metal']==192
        assert len(r['rows'])==len({(t['offset'],t['dtype'],tuple(t['shape'])) for t in r['rows']})==24
        for row in r['rows']:
            assert len(row['first_ms'])==len(row['warm_ms'])==2
            assert min(row['first_ms'])>0 and all(len(s)==7 and min(s)>0 for s in row['warm_ms'])
            assert row['median_ms']==list(map(median,row['warm_ms']))
            for value,stat in row['errors']:
                assert stat<1e-5 and value<{'torch.float32':1e-5,'torch.bfloat16':.008,'torch.float16':.001}[row['dtype']]
        assert g['calls']['triton.rms/metal']==2744 and max(g['relative_l2'])<1.e-4
        assert g['weights']==base['sha256'] and g['tokens']==base['generated']
        assert all(len(v)==6 and min(v)>0 for v in g['warm_ms'])
        assert g['median_ms']==list(map(median,g['warm_ms']))
        report[mode]=r
        report['generate-'+mode]=g
    for mode in ('mpsify','TorchDevice'):
        r=read(OUT/(mode+'.json'))
        assert r==dict(stage='import',missing='triton')
        report[mode]=r
    (ROOT/'evidence/round72/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
