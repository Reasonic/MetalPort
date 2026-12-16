import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round65'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round64/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round65/before')
    assert re.search(r'Ran 283 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=283)
    from inspect_clip import check
    assert report['runtime']==prev['runtime']
    report['suite_reused']='round64'
    for key in ('5-5-dynamic','2-5-source','5-2-source','2-2-source','2-2-dynamic'):
        r=read(OUT/(key+'.json'))
        shift,guidance,mode=key.split('-')
        assert r['mode']==mode and r['device']=='mps' and r['fallback']=='0'
        assert (r['shift'],r['guidance'],r['steps'],r['seed'])==(float(shift),float(guidance),20,108)
        assert r['calls']['to']==2 and r['calls']['tensor.cuda']==2 and len(r['latent_stats'])==20
        r['metrics']=check(OUT/(key+'.npy'))
        r['visual_review']='fail'
        report[key]=r
    assert report['2-2-source']['sha256']==report['2-2-dynamic']['sha256']
    for file in ('round51/clip-source.npy','round55/clip-native.npy'):
        assert hashlib.sha256((ROOT/'outputs'/file).read_bytes()).hexdigest()==report['5-5-dynamic']['sha256']
    report['matched_prior_native_and_source']=True
    (ROOT/'evidence/round65/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
