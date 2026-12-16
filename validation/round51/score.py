import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round51'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round50/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round51/before')
    assert re.search(r'Ran 258 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT/'.cache/round52/before'),host=prev['host'],tests=258)
    import numpy as np
    from statistics import median
    assert report['runtime']==prev['runtime']
    report['suite_round']=50
    report['lock']=read(ROOT/'validation/round51/lock.json')
    report['encode']=read(OUT/'encode.json')
    assert report['encode']['device']=='mps' and report['encode']['fallback']=='0'
    assert report['encode']['context_sha256']==hashlib.sha256((OUT/'context.safetensors').read_bytes()).hexdigest()
    pins=read(ROOT/'evidence/round15/competitors.json')['competitors']
    for key in ('small-native','small-source','small-dynamic','small-mpsify','small-TorchDevice','clip-source','wide-source','lake-dynamic'):
        case,mode=key.split('-')
        row=read(OUT/(key+'.json'))
        file=OUT/(key+'.npy')
        assert row['device']=='mps' and row['fallback']=='0' and row['seed']==108
        assert row['mode']==mode and row['case']==case and row['motion']>0
        assert row['output_sha256']==hashlib.sha256(file.read_bytes()).hexdigest()
        y=np.load(file)
        assert np.isfinite(y).all() and list(y.shape)==row['shape']
        if mode in ('source','dynamic'):
            assert row['calls']['to']==row['calls']['tensor.cuda']==2
        if mode in ('mpsify','TorchDevice'):
            row['revision']=pins[mode]
        if case=='small':
            assert y.shape==(1,9,3,160,256) and row['steps']==4 and row['guidance']==1
            assert len(row['warm_s'])==3 and row['median_s']==median(row['warm_s'])
            if mode=='native':
                native=y
            row['mae']=float(np.abs(y-native).mean())
            row['exact']=bool(np.array_equal(native,y))
            assert mode=='TorchDevice' or row['exact']
        else:
            shape,steps,scale={'clip':((1,17,3,192,320),20,5.),'wide':((1,17,3,384,640),25,5.),
                               'lake':((1,9,3,544,960),28,3.5)}[case]
            assert y.shape==shape and row['steps']==steps and row['guidance']==scale
            mp4=OUT/('sailboat.mp4' if case=='clip' else key+'.mp4')
            row['mp4_sha256']=hashlib.sha256(mp4.read_bytes()).hexdigest()
        report[key]=row
    report['decoder']=read(OUT/'decoder.json')
    assert report['decoder']['relative_l2']<1e-5
    (ROOT/'evidence/round51/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
