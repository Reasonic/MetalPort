import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round49'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round48/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round49/before')
    assert re.search(r'Ran 255 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=255,before=read(OUT/'before.json'))
    if (OUT/'wheel.log').exists():
        assert re.search(r'Ran 255 tests .*\n\nOK\n',(OUT/'wheel.log').read_text())
        assert runtime(ROOT/'.cache/round49/isolated')==report['runtime']
        report['wheel_tests']=255
    assert report['before']['review']>0
    report['unfused_runtime']=runtime(ROOT/'.cache/round49/unfused')
    changed={k for k,v in report['runtime'].items() if report['unfused_runtime'].get(k)!=v}
    assert changed=={'row_fusion.py','vector.py'}
    pins=read(ROOT/'evidence/round15/competitors.json')
    for mode in ('mpsify','TorchDevice'):
        data=read(OUT/(mode+'.json'))
        assert data==dict(missing='triton')
        report[mode]=dict(**data,revision=pins['competitors'][mode])
    for mode in ('source','dynamic'):
        for prefix,backend in [('torch-','torch'),('','metal')]:
            data=read(OUT/(prefix+mode+'.json'))
            assert data['device']=='mps' and data['mode']==mode and data['fallback']=='0'
            assert data['source']==report['before']['source']
            assert data['calls']['triton.rows/'+backend]==324
            rows=data['rows']
            assert len(rows)==len({(r['op'],r['dtype'],tuple(r['shape'])) for r in rows})==36
            for r in rows:
                assert r['exact'] and len(r['first_ms'])==len(r['ms'])==2
                assert min(r['first_ms'])>0 and all(len(t)==8 and min(t)>0 for t in r['ms'])
            report[prefix+mode]=data
        new=report[mode]['rows']
        old=report['torch-'+mode]['rows']
        assert all((n['shape'],n['dtype'],n['op'])==(o['shape'],o['dtype'],o['op']) for n,o in zip(new,old))
        report[mode]['faster_than_native']=sum(r['median_ms'][1]<r['median_ms'][0] for r in new)
        report[mode]['faster_than_unfused']=sum(n['median_ms'][1]<o['median_ms'][1] for n,o in zip(new,old))
    (ROOT/'evidence/round49/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
