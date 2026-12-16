import json
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round69'


def read(p):
    return json.loads(p.read_bytes())


def runtime(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'metalport').iterdir())
            if p.suffix in ('.py','.metal','.cu')}


def main():
    prev=read(ROOT/'evidence/round68/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round69/before')
    assert re.search(r'Ran 302 tests .*\n\nOK\n',(OUT/'tests.log').read_text())
    report=dict(runtime=runtime(ROOT),host=prev['host'],tests=302,before=read(OUT/'before.json'))
    from statistics import median
    from safetensors.torch import load_file
    import torch
    assert re.search(r'Ran 302 tests .*\n\nOK\n',(OUT/'wheel-tests.log').read_text())
    assert runtime(ROOT/'.cache/round69/unpacked')==report['runtime']
    report['wheel_tests']=302
    assert report['before']['review']>0 and len(report['before']['rejected'])==4
    assert report['runtime'].keys()==prev['runtime'].keys()
    assert {k for k,v in report['runtime'].items() if prev['runtime'][k]!=v}=={
        'cuda_launch.py','cuda_subset.py'}
    for mode in ('source','dynamic'):
        r=read(OUT/(mode+'.json'))
        assert r['device']=='mps' and r['fallback']=='0' and r['mode']==mode
        assert r['calls']['cuda_subset/volume']==r['calls']['cuda_subset/metal']==450
        assert len(r['rows'])==45 and len({(t['name'],tuple(t['block']),tuple(t['xyz']))
                                          for t in r['rows']})==45
        for row in r['rows']:
            assert row['exact'] and len(row['first_ms'])==len(row['warm_ms'])==2
            assert min(row['first_ms'])>0 and all(len(s)==9 and min(s)>0 for s in row['warm_ms'])
            assert row['median_ms']==list(map(median,row['warm_ms']))
            assert row['grid']==[(n-1)//b+1 for n,b in zip(row['xyz'],row['block'])]
        r['faster_cases']=sum(t['median_ms'][1]<t['median_ms'][0] for t in r['rows'])
        report[mode]=r
    for mode in ('mpsify','TorchDevice'):
        r=read(OUT/(mode+'.json'))
        assert r==dict(stage='import',missing='cupy')
        report[mode]=r
    wan={}
    native=load_file(str(OUT/'native.safetensors'))
    cpu=load_file(str(OUT/'cpu.safetensors'))
    assert native.keys()==cpu.keys()=={'cond','uncond','cond0','cond14','cond29',
                                      'uncond0','uncond14','uncond29','guided','next'}
    baseline=read(ROOT/'outputs/round65/5-5-dynamic.json')
    for mode in ('cpu','native','source','dynamic'):
        r=read(OUT/f'wan-{mode}.json')
        assert r['mode']==mode and r['fallback']=='0' and r['timestep']==999
        assert r['device']==('cpu' if mode=='cpu' else 'mps')
        assert r['revision']==read(ROOT/'validation/round51/lock.json')['revision']
        assert len(r['branch_s'])==2 and min(r['branch_s'])>0
        if mode!='cpu':
            assert r['stats']==baseline['latent_stats'][0]
        if mode in ('source','dynamic'):
            state=load_file(str(OUT/f'{mode}.safetensors'))
            assert state.keys()==native.keys() and all(torch.equal(v,native[k]) for k,v in state.items())
            r['native_identical']=sorted(native)
            assert r['guidance']['fp32_identical'] and r['calls']['cuda_subset/volume']==10
            assert r['calls']['to']==1 and r['calls']['tensor.cuda']==2
            assert all(len(s)==10 for s in r['guidance']['samples_ms'])
            assert r['guidance']['median_ms']==[median(s[1:]) for s in r['guidance']['samples_ms']]
        wan[mode]=r
    def error(a,b):
        assert a.shape==b.shape and a.dtype==b.dtype==torch.float32
        return dict(relative_l2=float((a-b).norm()/b.norm()),max_abs=float((a-b).abs().max()))
    wan['native_vs_cpu']={k:error(native[k],v) for k,v in cpu.items()}
    guide=native['uncond']+5*(native['cond']-native['uncond'])
    wan['fp32_guidance_vs_cpu']=error(guide,cpu['guided'])
    wan['bf16_vs_fp32_guidance']=error(native['guided'],guide)
    path=read(OUT/'trajectory.json')
    assert len(path['remaining_s'])==19 and len(path['stats'])==20
    assert path['stats'][0]==wan['cpu']['stats']
    import numpy as np
    frames={}
    decodes={}
    for device in ('cpu','mps'):
        fp=read(OUT/f'fp32-{device}.json')
        f=OUT/f'fp32-{device}.npy'
        assert fp['device']==device and fp['sha256']==hashlib.sha256(f.read_bytes()).hexdigest()
        assert len(fp['exposure'])==17 and fp['vae_s']>0
        frames[device]=np.load(f,allow_pickle=False)
        assert frames[device].shape==(1,17,3,192,320) and np.isfinite(frames[device]).all()
        decodes[device]=fp
    diff=np.abs(frames['cpu']-frames['mps'])
    wan['cpu_trajectory']=dict(**path,decodes=decodes,vae_mae=float(diff.mean()),
                               vae_max_abs=float(diff.max()),prior_bf16_last=baseline['latent_stats'][-1])
    review=read(ROOT/'validation/round69/review.json')
    if all(decodes[k]['sha256']==review[k] for k in ('cpu','mps')):
        wan['cpu_trajectory']['visual_review']=review
    else:
        wan['cpu_trajectory']['visual_review']='Review required for different output hashes'
    report['wan']=wan
    (ROOT/'evidence/round69/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
