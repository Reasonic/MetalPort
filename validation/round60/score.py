import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round60'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round59/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round60/before')
    assert re.search(r'Ran 271 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=271)
    import numpy as np
    from statistics import median
    assert report['runtime']==prev['runtime']
    report['suite_round']=59
    report['lock']=read(ROOT/'validation/round60/lock.json')
    report['text']=read(OUT/'text.json')
    assert report['text']['device']=='cpu'
    assert hashlib.sha256((OUT/'context.safetensors').read_bytes()).hexdigest()==report['text']['sha256']
    for key in ('small-native','small-source','small-dynamic','small-mpsify','small-TorchDevice','sample-source'):
        case,mode=key.split('-')
        r=read(OUT/(key+'.json'))
        assert r['mode']==mode and r['case']==case and r['fallback']=='0' and r['device']=='mps'
        assert r['guidance']==1. and r['seed']==108 and r['std']>.04
        file=OUT/(key+'.npy')
        assert hashlib.sha256(file.read_bytes()).hexdigest()==r['sha256']['frames']
        y=np.load(file)
        assert np.isfinite(y).all() and list(y.shape)==r['shape']
        if mode in ('source','dynamic'):
            assert r['calls']['to']==2 and r['calls']['tensor.cuda']>=2
        if mode in ('mpsify','TorchDevice'):
            r['revision']=read(ROOT/'evidence/round15/competitors.json')['competitors'][mode]
        if case=='small':
            assert y.shape==(1,3,384,384) and r['steps']==4
            assert len(r['warm_s'])==3 and r['median_s']==median(r['warm_s'])
            if mode=='native':
                native=y
                noise=r['sha256']['noise']
            assert r['sha256']['noise']==noise
            r['mae']=float(np.abs(y-native).mean())
            r['exact']=bool(np.array_equal(native,y))
            assert mode in ('mpsify','TorchDevice') or r['exact']
        else:
            assert y.shape==(1,3,576,768) and r['steps']==4
            r['png_sha256']=hashlib.sha256((OUT/(key+'.png')).read_bytes()).hexdigest()
        report[key]=r
    (ROOT/'evidence/round60/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
