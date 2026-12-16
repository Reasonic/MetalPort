import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round44'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round43/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round44/before')
    assert re.search(r'Ran 236 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=236,before=read(OUT/'before.json'))
    assert min(report['before']['review'].values())>0 and report['before']['wrapper']
    report['control']=read(OUT/'control.json')
    assert all(not r['flip_errors'] for r in report['control'] if r['method']=='cat')
    report['scan_before']=read(OUT/'scan-before.json')
    report['pool_before']=read(OUT/'pool-before.json')
    pins=read(ROOT/'evidence/round15/competitors.json')
    for mode in ('mpsify','TorchDevice'):
        item=read(OUT/(mode+'.json'))
        assert item['missing']=='cupy'
        report[mode]=dict(**item,revision=pins['competitors'][mode])
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['device']=='mps' and r['fallback']=='0' and r['calls']['cuda_subset/metal']==216
        assert len(r['rows'])==24 and r['calls']['cpp_extension/generated']==54
        assert all(t['max_abs']<2e-6 and len(t['ms'][0])==len(t['ms'][1])==8 for t in r['rows'])
        r['scan']=read(OUT/('scan-'+mode+'.json'))
        assert r['scan']['calls']['pad/constant_vector']==18
        assert all(not row[key] for row in r['scan']['rows'] for key in ('padding','total','maximum','scan'))
        r['pool']=read(OUT/('pool-'+mode+'.json'))
        assert r['pool']['input_digest']==report['pool_before']['input_digest']
        assert r['pool']['errors']==[0]*9 and r['pool']['groups']==1027
        for row in r['rows']:
            if row['n']==1048587:
                print(mode,row['name'],[round(v,4) for v in row['median_ms']],row['max_abs'])
        print('Worst absolute error',max(row['max_abs'] for row in r['rows']))
        report[mode]=r
    (ROOT/'evidence/round44/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
