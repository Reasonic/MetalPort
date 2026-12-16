import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round80'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round79/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round80/before')
    assert re.search(r'Ran 326 tests .*\n\nOK\n',(ROOT/'outputs/round79/tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=326,suite_reused="round79")
    from statistics import median
    assert re.search(r'Ran 326 tests .*\n\nOK\n',(ROOT/'outputs/round79/wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round79/unpacked')==report['runtime']
    report['wheel_tests']=326
    assert report['runtime']==prev['runtime']
    report['denoiser_runtime']='round78'
    tag='704x1280x17x20-5-5-source'
    r=read(OUT/(tag+'.json'))
    source=ROOT/'outputs/round70'
    assert r['latent']==read(source/(tag+'.json'))
    z=r['latent']
    assert z['sha256']==hashlib.sha256((source/(tag+'.npy')).read_bytes()).hexdigest()
    assert z['mode']=='source' and z['fallback']=='0' and z['device']=='mps' and z['steps']==20
    assert z['seed']==108 and z['guidance']==z['shift']==5 and z['shape']==[1,48,5,44,80]
    assert len(z['sampled_driver_bytes'])==len(z['latent_stats'])==20
    review=read(Path(__file__).with_name('review.json'))
    assert review['sha256']==r['sha256']==hashlib.sha256((OUT/(tag+'.png')).read_bytes()).hexdigest()
    assert review['frame']==0 and 0<=r['clipped']<=1
    report['preview']=r
    report['review']=review
    (ROOT/'evidence/round80/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
