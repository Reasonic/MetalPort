import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round63'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round62/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round63/before')
    assert re.search(r'Ran 280 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=280,before=read(OUT/'before.json'))
    from statistics import median
    assert report['before']['kernels']==4 and report['before']['review']>0
    assert len(report['before']['rejected'])==2
    report['features_before']=read(OUT/'features-before.json')
    assert report['features_before']['review']>0
    report['control']=read(OUT/'singleton.json')
    assert all(v['flip_errors']==0 for v in report['control'])
    for mode in ('source','dynamic'):
        for prefix,n,c in [('',66,396),('features-',4,36)]:
            r=read(OUT/f'{prefix}{mode}.json')
            assert r['mode']==mode and r['fallback']=='0' and r['device']=='mps'
            assert r['calls']['cuda_subset/dynamic_shared']==c and len(r['rows'])==n
            for row in r['rows']:
                if prefix:
                    assert row['tree_exact'] and max(v['relative_l2'] for v in row['errors'])<1e-5
                    samples=row['ms']
                else:
                    assert row['exact'] and r['calls']['cpp_extension/generated']==36
                    samples=row['warm_ms']
                assert len(samples)==2 and all(len(s)==(8 if prefix else 5) and min(s)>0 for s in samples)
                assert row['median_ms']==list(map(median,samples))
            report[prefix+mode]=r
    for mode in ('mpsify','TorchDevice'):
        r=read(OUT/f'{mode}.json')
        assert r['missing']=='cupy'
        report[mode]=r
    (ROOT/'evidence/round63/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
