import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round82'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round81/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round82/before')
    assert re.search(r'Ran 328 tests .*\n\nOK\n',(ROOT/'outputs/round81/tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=328,suite_reused="round81")
    from statistics import median
    assert re.search(r'Ran 328 tests .*\n\nOK\n',(ROOT/'outputs/round81/wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round81/unpacked')==report['runtime']
    report['wheel_tests']=328
    assert report['runtime']==prev['runtime']
    tag='384x640x17x20-5-5-source'
    r=read(OUT/(tag+'-preview.json'))
    source=OUT
    assert r['latent']==read(source/(tag+'.json'))
    z=r['latent']
    assert z['sha256']==hashlib.sha256((source/(tag+'.npy')).read_bytes()).hexdigest()
    assert z['mode']=='source' and z['fallback']=='0' and z['device']=='mps' and z['steps']==20
    assert z['seed']==108 and z['guidance']==z['shift']==5 and z['shape']==[1,48,5,24,40]
    assert len(z['sampled_driver_bytes'])==len(z['latent_stats'])==20
    review=read(Path(__file__).with_name('review.json'))
    assert review['sha256']==r['sha256']==hashlib.sha256((OUT/(tag+'-preview.png')).read_bytes()).hexdigest()
    assert review['frame']==0 and 0<=r['clipped']<=1
    assert z['scheduler']=='FlowMatchEulerDiscreteScheduler' and len(z['timesteps'])==20
    ref=read(ROOT/'evidence/round75/results.json')[tag]
    for key in ('mode','device','seed','fallback','shape','guidance','shift','steps'):
        assert z[key]==ref['latent'][key]
    for mode in ('native','dynamic'):
        label=tag.replace('source',mode)
        alt=read(OUT/(label+'.json'))
        assert alt['mode']==mode
        for k in ('scheduler','timesteps','shift','guidance','steps','seed','shape','device','fallback','sha256'):
            assert z[k]==alt[k]
        assert z['sha256']==hashlib.sha256((OUT/(label+'.npy')).read_bytes()).hexdigest()
        assert bool(alt['calls'])==(mode=='dynamic')
        report[mode]=alt
    full=read(OUT/(tag+'-mps.json'))
    assert full['sha256']==hashlib.sha256((OUT/(tag+'-mps.npy')).read_bytes()).hexdigest()
    assert full['device']=='mps' and not full['tiled'] and full['shape']==[1,17,3,384,640]
    assert review['full_sha256']==full['sha256'] and 0<full['motion']<1
    assert review['result']=='pass' and review['frames']==list(range(17))
    stream=read(OUT/'stream.json')['streams'][0]
    assert (stream['width'],stream['height'],int(stream['nb_read_frames']))==(640,384,17)
    report['encoded']=stream
    report['full']=full
    report['control']=ref
    report['preview']=r
    report['review']=review
    (ROOT/'evidence/round82/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
