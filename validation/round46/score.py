import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round46'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round45/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round46/before')
    assert re.search(r'Ran 242 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=242,before=read(OUT/'before.json'))
    assert len(report['before']['review'])==5 and min(report['before']['review'].values())>0
    report['before']['transfer']=read(OUT/'features-before.json')
    assert report['before']['transfer']['review']>0
    pins=read(ROOT/'evidence/round15/competitors.json')
    for mode in ('mpsify','TorchDevice'):
        item=read(OUT/(mode+'.json'))
        assert item==dict(missing='cupy',stage='import')
        report[mode]=dict(**item,revision=pins['competitors'][mode])
    for mode in ('source','dynamic'):
        trial=read(OUT/(mode+'.json'))
        transfer=read(OUT/('features-'+mode+'.json'))
        for job in (trial,transfer):
            assert job['mode']==mode and job['fallback']=='0' and job['device']=='mps'
            assert job['calls']['cuda_subset/metal']==9*len(job['rows'])
            for row in job['rows']:
                assert row['tree_exact'] and len(row['ms'])==2
                assert all(len(times)==8 and min(times)>0 for times in row['ms'])
                assert len(row['first_ms'])==2 and min(row['first_ms'])>0
        for op,count in [('sum',135),('min',54),('max',54)]:
            assert trial['calls']['cuda_subset/reduce_'+op]==count
        assert transfer['calls']['cuda_subset/reduce_sum']==36
        assert len(trial['rows'])==27 and len(transfer['rows'])==4
        assert {r['kernel'] for r in trial['rows']}==set(report['before']['review'])
        for row in trial['rows']:
            assert row['groups']==(row['n']-1)//row['block']+1
            assert row['max_abs_vs_fp64'][1]<3e-5
        assert {(r['model'],*r['shape']) for r in transfer['rows']}=={
            (name,n,width) for name,width in [('qwen',896),('fastwan',1536)] for n in (7,1027)}
        assert all(e['relative_l2']<1e-5 for r in transfer['rows'] for e in r['errors'])
        report[mode]=dict(**trial,transfer=transfer)
    (ROOT/'evidence/round46/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
