"""Validate the unchanged scripts separately from the common-operator control."""
from run import (ROOT, HERE, OUT, E, models, pairs, competitors, src, read, sha, write)
from bench import base, order
from PIL import Image
from statistics import median
import numpy as np
import math, json

def load(p):
    row=read(p/'status.json')
    assert row['exit']==0 and row['sha256']==sha(p/'result.npy')
    assert row['device']==('cpu' if p.name=='cpu' else 'mps') and row['fallback']=='0'
    a=np.load(p/'result.npy',allow_pickle=False)
    assert np.isfinite(a).all() and a.dtype==np.float32
    return a,row

def psnr(a,b,peak=1.):
    mse=np.mean((a.astype('float64')-b.astype('float64'))**2)
    return 10*math.log10(peak**2/mse) if mse else 'identical'

def png(p):
    with Image.open(p) as im:return np.array(im.convert('RGB'),dtype='int32')

def cli():
    report={}
    for k in [*models,'cuda','splat']:
        report[k]={}
        for pair in (['inputs'] if k in models else pairs):
            d=OUT/'current'/k/pair
            refpath=d/'cpu' if k in models else OUT/'native/splat'/pair/'cpu'
            ref,ctrl=load(refpath)
            rows={'cpu_reference':ctrl}
            if k not in models:
                target=png(src('cuda')/'middlebury'/pair/'frame10i11.png')
                rgb=png(refpath/'frame.png')
                ctrl['target_db']=psnr(rgb,target,255.)
            extra={'tuned':OUT/'tuned/cuda'/pair/'source'} if k=='cuda' else {}
            if k=='splat' and pair==pairs[0]:
                extra={'compiler-'+mode:OUT/'compiler/splat'/pair/mode for mode in ['source','dynamic']}
            modes=(['cpu'] if k=='cuda' else [])+['source','dynamic']
            for m,path in ({m:d/m for m in modes}|extra).items():
                a,row=load(path)
                assert a.shape==ref.shape
                row['max_abs']=float(abs(a-ref).max())
                if k in models:
                    assert a.shape==(2,1000) and row['calls']['selective_scan_fn/metal']==row['layers']['MambaVisionMixer']
                    row['relative_l2']=float(np.linalg.norm(a-ref)/np.linalg.norm(ref))
                    assert row['relative_l2']<1e-4
                    for ar,record in [(ref,ctrl),(a,row)]:
                        record['top5']=(-ar).argsort(axis=1)[:,:5].tolist()
                    assert row['top5']==ctrl['top5']
                    plain,plainrow=load(OUT/'plain'/k/pair/m)
                    assert np.array_equal(a,plain) and plainrow['calls']==row['calls']
                    rows['plain-'+m]=plainrow
                else:
                    assert row['layers']['Conv2d']==224
                    label='splat/scatter' if m=='cpu' else ('grid_input/metal' if k=='splat' else 'splat/metal')
                    assert row['calls'][label]==6
                    frame=png(path/'frame.png')
                    assert frame.shape==rgb.shape==target.shape
                    row.update(float_db=psnr(a,ref),pixel_db=psnr(frame,rgb,255.),
                               max_pixel=int(abs(frame-rgb).max()),target_db=psnr(frame,target,255.),
                               changed_channels=int(np.count_nonzero(frame-rgb)),png_sha256=sha(path/'frame.png'))
                    assert row['float_db']>85 and row['max_pixel']<=3 and abs(row['target_db']-ctrl['target_db'])<.01
                rows[m]=row
                print(k,pair,m,row.get('relative_l2',row.get('float_db')),row.get('max_pixel'),row.get('target_db'))
            report[k][pair]=rows
    return report

def resident():
    trials={}
    for k,m,i in order():
        p=base/f'{k}-{i}-{m}.json'
        row=read(p)
        assert row['device']=='mps' and row['fallback']=='0' and row['dtype']=='float32'
        assert row['output_sha256']==sha(p.with_suffix('.npy')) and len(row['ms'])==5
        assert row['median_ms']==median(row['ms']) and row['layers']['Conv2d']
        r=np.load(OUT/'current'/k/('inputs' if k in models else pairs[0])/'source/result.npy',allow_pickle=False)[:1]
        a=np.load(p.with_suffix('.npy'),allow_pickle=False)
        assert a.shape==r.shape
        row['max_abs_vs_source']=float(abs(a-r).max())
        assert row['max_abs_vs_source']<1e-5
        if k in models:
            assert row['calls']['selective_scan_fn/metal']==8*row['layers']['MambaVisionMixer']
        else:
            assert row['calls']['splat/scatter' if m=='scatter' else 'splat/metal']==48
        trials.setdefault(k,{}).setdefault(m,[]).append(row)
    summary={}
    for k,runs in trials.items():
        summary[k]={}
        ref=runs['native'][0]
        for m,rows in runs.items():
            assert len(rows)==3 and all(r['layers']==ref['layers'] and r['input_sha256']==ref['input_sha256'] for r in rows)
            summary[k][m]=dict(ms=median(x['median_ms'] for x in rows),setup_s=median(x['setup_s'] for x in rows),
                peak_rss_bytes=max(x['rss_bytes'] for x in rows))
    return dict(summary=summary,trials=trials,order=list(order()),
                protocol='Shared operators for resident controls. CPU checkpoint map for non-MetalPort video runs. Setup excludes interpreter and warmup. One placement pass, two warmups, five synchronized forwards. FP32 MPS, fallback disabled.')

def calibration():
    rows=[]
    for i in (3,4,5):
        for m in (['source','calibrated'] if i%2 else ['calibrated','source']):
            path=OUT/'calibration'/f'cuda-{i}-{m}.json'
            row=read(path)
            out=path.with_suffix('.npy')
            assert row['output_sha256']==sha(out)
            assert row['input_sha256']==read(base/'cuda-0-native.json')['input_sha256']
            assert row['device']=='mps' and row['fallback']=='0'
            ref=np.load(OUT/'current/cuda/RubberWhale/source/result.npy')
            row['max_abs_vs_source']=float(abs(np.load(out)-ref).max())
            assert row['max_abs_vs_source']<1e-5
            rows.append(dict(mode=m,**row))
    return dict(trials=rows,first_ms_includes_hooks=True)

def failures():
    results={}
    for group in ['release','release_checked','release_valid','release_alt','scan','strict','compare','native','defaults','compiler']:
        for p in sorted((OUT/group).glob('*/*/*/status.json')):
            path=p.parent
            row=read(p)
            if group=='defaults':row.update(read(path/'defaults.json'))
            if 'error' not in row:
                assert group in ('native','compiler')
                continue
            if 'grid_sampler_2d_backward' in row['error']:
                row['error']='MPS lacks aten::grid_sampler_2d_backward'
            raw=(path/'stderr.log').read_text()
            if 'Unsupported global: GLOBAL argparse.Namespace' in raw:row['error']='Checkpoint contains argparse.Namespace metadata'
            if group=='scan' and "No module named 'mamba_ssm'" in raw:row['error']='Spawned loader reimported mamba_ssm outside the compatibility context'
            results[str(path.relative_to(OUT))]=row
    return results

if __name__=='__main__':
    E.mkdir(exist_ok=True,parents=True)
    for name,data in [('cli',dict(successes=cli(),other_runs=failures(),source_lock_sha256=sha(HERE/'lock.json'),
        runtime={p.name:sha(p) for p in sorted((ROOT/'metalport').iterdir()) if p.suffix in {'.py','.metal'}})),('resident',resident()),('calibration',calibration())]:
        s=json.dumps(data,allow_nan=False)
        assert not any(t in s for t in ('/Users/','/opt/','/private/','.cache/'))
        write(E/(name+'.json'),data)
