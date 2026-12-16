import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round62'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round61/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round62/before')
    assert re.search(r'Ran 277 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=277,before=read(OUT/'before.json'))
    from statistics import median
    assert report['before']['unscaled_relative_l2']>1 and 'buffers' in report['before']['cache']
    lock=read(Path(__file__).with_name('ranges.json'))
    assert len(lock)==22
    report['expert_ranges_sha256']=hashlib.sha256(Path(__file__).with_name('ranges.json').read_bytes()).hexdigest()
    for mode in ('cpu','control','source','dynamic'):
        data=read(OUT/f'{mode}.json')
        assert data['device']==('cpu' if mode=='cpu' else 'mps') and data['fallback']=='0'
        assert data['mode']==mode and data['revision']=='e815299b0bcbac849fa540c768ef21845365c9eb'
        assert len(data['ids'])==3 and all(len(v)==8 for v in data['ids'])
        assert {str(i) for row in data['ids'] for i in row}==set(lock)
        if mode!='cpu':
            assert data['ids']==report['cpu']['ids']
        assert data['calls'].get('e4m3.unpack/metal',0)==(148 if mode in ('source','dynamic') else 0)
        assert [r['layout'] for r in data['results']]==['absorb','naive']
        for r in data['results']:
            assert r['load_s']>0 and r['unchanged_prefix'] and r['unused_zero']
            assert r['cache_bytes']==4097*4*(576 if r['layout']=='absorb' else 128*320)
            assert len(r['relative_l2'])==9 and max(r['relative_l2'].values())<1e-4
            assert len(r['warm_ms'])==2 and all(len(v)==5 and min(v)>0 for v in r['warm_ms'])
            assert r['median_ms']==[median(s) for s in r['warm_ms']]
        report[mode]=data
    (ROOT/'evidence/round62/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
