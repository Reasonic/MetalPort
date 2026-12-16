import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round95'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round94/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round95/before')
    assert re.search(r'Ran 367 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=367,before=read(OUT/'before.json'))
    from statistics import median
    assert re.search(r'Ran 367 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round95/unpacked')==report['runtime']
    report['wheel_tests']=367
    assert report['before']==dict(batch=False)
    assert {k for k,v in report['runtime'].items() if prev['runtime'].get(k)!=v}=={'sharding.py'}
    base=read(ROOT/'evidence/round52/results.json')['qwen-source']
    for mode in ('source','dynamic'):
        for rank in (0,1):
            key=f'{mode}-{rank}'
            r=read(OUT/(key+'.json'))
            assert r['mode']==mode and r['device']==('cpu' if rank else 'mps') and r['fallback']=='0'
            assert r['layers']==24 and r['rank']==rank and r['rejected']==5
            assert r['intervals']==[[rank*2432,(rank+1)*2432]]*24
            assert r['calls']['sharding/gloo_manifest']==1 and r['calls']['sharding/gloo_load']==24
            assert r['calls']['sharding/gloo_all_reduce']==768
            if not rank:
                assert r['sha256']==base['sha256'] and 0<=r['relative_l2']<1e-4
                for path in ('native','split'):
                    v=r[path]
                    assert v['tokens']==base['generated'] and len(v['warm_ms'])==3
                    assert v['median_ms']==median(v['warm_ms'])
                assert r['split']['allocated']<r['native']['allocated']
                print(mode,1-r['split']['allocated']/r['native']['allocated'],
                      r['split']['median_ms']/r['native']['median_ms'])
            report[key]=r
    (ROOT/'evidence/round95/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
