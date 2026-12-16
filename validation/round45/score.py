import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round45'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round44/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round45/before')
    assert re.search(r'Ran 239 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=239,before=read(OUT/'before.json'))
    assert len(report['before']['review'])==4 and min(report['before']['review'].values())>0
    report['before']['transfer']=read(OUT/'features-before.json')
    assert report['before']['transfer']['review']>0
    pins=read(ROOT/'evidence/round15/competitors.json')
    for mode in ('mpsify','TorchDevice'):
        item=read(OUT/(mode+'.json'))
        assert item['missing']=='cupy'
        report[mode]=dict(**item,revision=pins['competitors'][mode])
    for mode in ('source','dynamic'):
        trial=read(OUT/(mode+'.json'))
        transfer=read(OUT/('features-'+mode+'.json'))
        for job in (trial,transfer):
            assert job['mode']==mode and job['fallback']=='0' and job['device']=='mps'
        assert trial['calls']['cuda_subset/plane']==252 and transfer['calls']['cuda_subset/plane']==18
        assert len(trial['rows'])==28 and len(transfer['cases'])==2
        for row in trial['rows']+transfer['cases']:
            assert all(len(times)==8 and min(times)>0 for times in row['ms'])
            assert len(row['first_ms'])==2
        assert all(max(row['max_abs'])<2e-6 for row in trial['rows'])
        assert all(t['exact_epilogue'] and t['relative_l2']<1e-4 for t in transfer['cases'])
        report[mode]=dict(**trial,transfer=transfer)
    assert report['source']['transfer']['cases'][0]['name']=='minilm'
    assert report['source']['transfer']['cases'][1]['name']=='fastwan'
    (ROOT/'evidence/round45/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
