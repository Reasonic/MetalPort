from pathlib import Path
import hashlib
import re
import json

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round33'


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=json.loads((ROOT/'evidence/round32/results.json').read_bytes())
    assert prev['runtime']==runtime(ROOT/'.cache/round33/before')
    assert re.search(r'Ran 214 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=214)
    for mode in ('before','source','dynamic'):
        r=json.loads((OUT/(mode+'.json')).read_bytes())
        assert r['device']=='mps' and r['fallback']=='0'
        if mode=='before':
            assert len(r['rows'])==3 and all('error' in v for v in r['rows'])
        else:
            assert len(r['rows'])==12 and r['calls']['cpp_extension/generated']==r['calls']['cuda_subset/metal']==108
            assert all(v['max_abs']<2e-6 and all(len(t)==8 for t in v['ms']) for v in r['rows'])
            old=json.loads((OUT/f'loaders-{mode}.json').read_bytes())
            assert old['rejected']==9 and len(old['errors'])==6 and max(old['errors'])<2e-6
            r['prior_bindings']=old
        report[mode]=r
    (ROOT/'evidence/round33/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
