import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round88'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    from statistics import median
    prev=read(ROOT/'evidence/round87/results.json')
    assert prev['runtime']==runtime(ROOT)
    assert prev['tests']==prev['wheel_tests']==340
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=340,wheel_tests=340,suite_reused='round87')
    for mode in ('native','source','dynamic','mpsify','TorchDevice'):
        r=read(OUT/(mode+'.json'))
        assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
        assert r['checkpoint']=='3b6c3a2703b07e14538993cadca08a5364822f93a303665204c055ffe254aea8'
        assert len(r['trace'])==54 and all(len(x)==2 for x in r['trace'])
        assert len({pair[0] for pair in r['trace']})==54
        assert len({pair[1] for pair in r['trace']})==53 and r['trace'][-1][1]==r['trace'][-2][1]
        assert len(r['warm'])==3 and all(0<x['load_s']<x['elapsed_s'] for x in r['warm'])
        assert r['median_s']==median(x['elapsed_s'] for x in r['warm'])
        assert 0<r['max_sample_bytes'][0]<=r['max_sample_bytes'][1]<8*1024**3
        report[mode]=r
        assert r['inputs']==report['native']['inputs'] and r['trace']==report['native']['trace']
        assert all(x['sha256']==report['native']['first']['sha256'] for x in [r['first'],*r['warm']])
        if mode in ('source','dynamic'):
            assert r['calls']=={'gguf/Q4_K':1730,'gguf/Q5_K':432,'tensor.cuda':28}
        else:
            assert not r['calls']
        print(mode,r['median_s'],median(x['load_s'] for x in r['warm']),r['max_sample_bytes'])
    (ROOT/'evidence/round88/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
