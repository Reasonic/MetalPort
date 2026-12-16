import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round50'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round49/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round50/before')
    assert re.search(r'Ran 258 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=258,before=read(OUT/'before.json'))
    assert report['before']['review']>0
    pins=read(ROOT/'evidence/round15/competitors.json')
    for mode in ('mpsify','TorchDevice'):
        data=read(OUT/(mode+'.json'))
        assert data==dict(missing='triton')
        report[mode]=dict(**data,revision=pins['competitors'][mode])
    for mode in ('source','dynamic'):
        data=read(OUT/(mode+'.json'))
        assert data['device']=='mps' and data['mode']==mode and data['fallback']=='0'
        assert data['source']==report['before']['source']
        assert data['calls']['triton.rows/torch']==432
        rows=data['rows']
        assert len(rows)==len({(r['op'],r['dtype'],tuple(r['shape']),len(r['grid'])) for r in rows})==48
        for r in rows:
            assert r['exact_native'] and len(r['first_ms'])==len(r['ms'])==2
            assert min(r['first_ms'])>0 and all(len(t)==8 and min(t)>0 for t in r['ms'])
            assert max(r['relative_l2'])<.002
            assert r['grid'][0]==r['shape'][0] and len(r['grid']) in (1,2)
            if len(r['grid'])==2:
                assert r['grid'][1]==(r['shape'][1]-1)//r['block']+1
        report[mode]=data
    (ROOT/'evidence/round50/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
