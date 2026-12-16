import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round78'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round77/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round78/before')
    assert re.search(r'Ran 322 tests .*\n\nOK\n',(ROOT/'outputs/round77/tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=322,suite_reused="round77")
    from statistics import median
    assert re.search(r'Ran 322 tests .*\n\nOK\n',(ROOT/'outputs/round77/wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round77/unpacked')==report['runtime']
    report['wheel_tests']=322
    assert report['runtime']==prev['runtime']
    fixture=read(ROOT/'evidence/round75/results.json')['generate-source']
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
        assert r['weights']==fixture['weights'] and r['sha256']==fixture['sha256']
        assert len(r['prompt'])==509 and len(r['tokens'])==8 and max(r['relative_l2'])<1e-4
        assert r['median_ms']==list(map(median,r['warm_ms']))
        assert all(len(t)==4 and min(t)>0 for t in r['warm_ms'])
        assert r['calls']['paged_cache/partition_metal']==840 and r['calls']['paged_cache/write']==960
        assert r['calls']['paged_cache/single_partition']==360 and r['calls']['paged_cache/attention_v2']==840
        report[mode]=r
    for k in ('prompt','tokens'):
        assert report['source'][k]==report['dynamic'][k]
    (ROOT/'evidence/round78/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
