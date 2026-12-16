import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round42'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round41/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round42/before')
    assert re.search(r'Ran 232 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=232,before=read(OUT/'before.json'))
    from statistics import median
    caps=report['capabilities']=read(OUT/'capabilities.json')
    for key in ('False','True'):
        assert caps[key]['upload'] and caps[key]['add'] and caps[key]['multiply']
    report['cpu']=read(OUT/'cpu.json')
    for mode in ('before','mpsify','TorchDevice'):
        r=report[mode]=read(OUT/(mode+'.json'))
        assert r['missing']=='diff_gaussian_rasterization'
    report['competitors']=read(ROOT/'evidence/round15/competitors.json')['competitors']
    for mode in ('source','dynamic'):
        trials=[read(OUT/f'{mode}-{i}.json') for i in 'abc']
        for t in trials:
            assert t['device']=='mps' and t['fallback']=='0' and t['lock']==report['cpu']['lock']
            assert t['calls']['gaussian_rasterize/metal']==18 and t['points']==16384
            assert [row['angle'] for row in t['views']]==[0,35,-60]
            for row in t['views']:
                assert row['psnr']>80 and row['mae']<1e-5 and row['radii_differ']==row['visibility_differ']==0
        report[mode]=dict(trials=trials,predict_ms=median(median(t['prediction_ms'][1:]) for t in trials),
                          render_ms=[median(median(t['views'][i]['ms'][1:]) for t in trials) for i in range(3)])
    (ROOT/'evidence/round42/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
