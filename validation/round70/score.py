import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round70'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round69/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round70/before')
    assert re.search(r'Ran 306 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=306,before=read(OUT/'before.json'))
    from statistics import median
    assert re.search(r'Ran 306 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round70/unpacked')==report['runtime']
    report['wheel_tests']=306
    assert report['before']['review'] and len(report['before']['rejected'])==3
    assert {k for k,v in report['runtime'].items() if prev['runtime'].get(k)!=v}=={
        'cuda_launch.py','cuda_subset.py'}
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['device']=='mps' and r['fallback']=='0' and r['mode']==mode
        assert r['calls']['cuda_subset/pitched']==r['calls']['cuda_subset/metal']==302
        assert len(r['rows'])==30 and len({(t['name'],t['offset'],tuple(t['shape']))
                                          for t in r['rows']})==30
        for row in r['rows']:
            assert row['exact'] and len(row['first_ms'])==len(row['warm_ms'])==2
            assert min(row['first_ms'])>0 and all(len(s)==9 and min(s)>0 for s in row['warm_ms'])
            assert row['median_ms']==list(map(median,row['warm_ms']))
        assert all(t['pitch']==512 and t['rows']==4096 and t['exact'] for t in r['transfer'])
        assert [t['width'] for t in r['transfer']]==[45,19]
        r['faster_cases']=sum(t['median_ms'][1]<t['median_ms'][0] for t in r['rows'])
        report[mode]=r
    for mode in ('mpsify','TorchDevice'):
        r=read(OUT/(mode+'.json'))
        assert r==dict(stage='import',missing='cupy')
        report[mode]=r
    enc=read(OUT/'encode.json')
    assert max(enc['relative_l2'])<1e-5 and enc['tokens']==[45,19]
    assert enc['new_sha']==hashlib.sha256((OUT/'context.safetensors').read_bytes()).hexdigest()
    report['encoder']=enc
    report['interrupted']='Stopped larger combined native run after severe system swap growth. No timing or output.'
    report['wan']={}
    for label in ['384x640x17x20-5-5-source','384x640x17x20-5-5-source-mps']:
        info=read(OUT/(label+'.json'))
        assert info['sha256']==hashlib.sha256((OUT/(label+'.npy')).read_bytes()).hexdigest()
        assert info['device']=='mps' and info['seconds']>0
        if label.endswith('source'):
            assert info['fallback']=='0' and info['calls']['tensor.cuda']==2 and info['calls']['to']==2
            assert len(info['sampled_driver_bytes'])==len(info['latent_stats'])==20
            assert info['shape']==[1,48,5,24,40]
        else:
            assert info['tiled'] and info['shape']==[1,17,3,384,640]
            review=read(ROOT/'validation/round70/review.json')
            if review['sha256']==info['sha256']:
                info['review']=review
        report['wan'][label]=info
    (ROOT/'evidence/round70/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
