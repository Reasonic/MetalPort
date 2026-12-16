"""Summarize the isolated nine-script runs with explicit failure categories."""
import json,hashlib,statistics,subprocess,sys
from pathlib import Path
import numpy as np
from PIL import Image
import demo
from demo import logs,base,root
sys.path.insert(0,str(root))
from compare_real import compare
from validate_real import MODELS,digest
target=root/'evidence/next'
target.mkdir(exist_ok=True,parents=True)
def read(p):return json.loads(p.read_text())
def save(n,x):(target/f'{n}.json').write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def status(d):
    s=read(d/'status.json')
    if (d/'run.json').is_file():s.update(read(d/'run.json'))
    if (d/'layers.json').is_file():
        placement=read(d/'layers.json')
        s['layers']=placement['mps_input_weight_output']
        if placement.get('first_logits'):
            a=np.array(placement['first_logits'])
            b=np.array(read(root/'evidence/dynamic-mps/nano-placement.json')['first_logits'])
            s['relative_l2_vs_fp16_mps']=float(np.linalg.norm(a-b)/np.linalg.norm(b))
            s['same_top']=bool(a.argmax()==b.argmax())
    return s
def file(d,n):
    return d/{'raft':'cones.npy','craft':'project/result/res_english.txt','rest':'GoPro/portrait.png'}[n]
def measure(n,d):
    ref={'raft':logs/'deps/raft/release-cpu','rest':logs/'vnext/rest/next-cpu','craft':logs/'base/craft/native-cpu'}[n]
    a,b=file(ref,n),file(d,n)
    result={'cpu_hash':digest(a),'mps_hash':digest(b)}
    if n=='raft':
        x,y=[np.load(f,allow_pickle=False).astype(float) for f in (a,b)]
        gt=np.array(Image.open(base/'disp2.png'),float)/4
        assert x.shape==y.shape==gt.shape and np.isfinite(y).all()
        err=abs(x-y)
        result.update(mean_abs=float(err.mean()),p99=float(np.percentile(err,99)),max_abs=float(err.max()),
                      bad1_vs_cpu=float((err>1).mean()),mean_epe_vs_gt=float(abs(y+gt)[gt>0].mean()),
                      cpu_epe_vs_gt=float(abs(x+gt)[gt>0].mean()),bad1_vs_gt=float((abs(y+gt)[gt>0]>1).mean()))
        assert err.mean()<0.01 and np.percentile(err,99)<0.1
    elif n=='rest':
        cpu,gpu=[np.array(Image.open(f),float) for f in (a,b)]
        assert cpu.shape==gpu.shape==(320,570,3)
        err=abs(cpu-gpu)
        result.update(max_abs=float(err.max()),changed=int((err!=0).sum()),values=err.size,
                      psnr_db=float(10*np.log10(255**2/np.mean(err**2))) if err.any() else None)
        assert err.max()<=1
    else:
        x,y=[np.loadtxt(f,delimiter=',') for f in (a,b)]
        assert x.shape[0]>0 and x.shape[1]==8 and np.array_equal(x,y)
        result.update(boxes=len(x),identical=True)
    return result
if __name__=='__main__':
    demo.verify()
    report=dict(commit='eb245a18ccdba9375857f544cdea832c5de01d94',commits=demo.lock['commits'],tests={},modes={},dependencies={})
    for n in ('raft','rest','craft'):
        result=report['tests'][n]={}
        for k,d in {'dynamic':logs/'vnext'/n/'next-mps','source':logs/'vnext'/n/'next-source-mps',
                    'release':logs/('deps' if n=='raft' else 'base')/n/'release-mps',
                    'release-source':logs/('competitors' if n=='raft' else 'deps')/n/'release-source-mps',
                    'TorchDevice':logs/'competitors'/n/'TorchDevice-mps','mpsify':logs/'competitors'/n/'mpsify-mps'}.items():
            r=result[k]=status(d)
            if r['exit']==0:
                assert r['layers'] and r['fallback']=='0'
                r['quality']=measure(n,d)
    for mode,ref in [('dynamic','dynamic-mps'),('source','tuned-mps')]:
        d=logs/('six-'+mode)
        report['modes'][mode]=compare(root/'evidence'/ref,d)
        for n,record in read(d/'results.json')['models'].items():
            report['tests'].setdefault(n,{})[mode]=record
            report['tests'][n]['release'+('-source' if mode=='source' else '')]=read(root/'evidence'/ref/'results.json')['models'][n]
    for n in MODELS:
        for rt in ['mpsify','TorchDevice']:
            s=status(logs/'six-others'/n/rt)
            if not s['exit']:
                assert s['layers'] and (s.get('matches') or (s['characters']==104 and s['starts'] and s['same_top']))
            report['tests'][n][rt]=s
    for path in ['dynamic','source','release','release-source','TorchDevice','mpsify']:
        print(path,[n for n,r in report['tests'].items() if not r[path].get('exit',0)])
    report['dependencies']=dict(craft='stock torchvision 0.24.1 lacks model_urls. Pure Python torchvision 0.14.1 VGG imported in isolated namespace.',raft='opt_einsum 3.4.0',rest='lmdb 1.7.5, natsort 8.4.0')
    save('support',report)
    summaries={}
    for task in ['nano','raft','rest']:
        results={}
        for mode in ['native','dynamic','source','mpsify','TorchDevice']:
            rows=[read(p) for p in sorted((logs/'resident').glob(task+'-*-'+mode+'.json'))]
            if len(rows)==3 and all(r.get('agrees') for r in rows):
                summary={k:statistics.median(r[k] for r in rows) for k in ['median_ms','setup_s','rss_bytes']}
                print(task,mode,round(summary['median_ms'],3),round(summary['setup_s'],2),int(summary['rss_bytes']/2**20))
            else:summary=None
            results[mode]=dict(runs=rows,summary=summary)
        summaries[task]=results
    save('resident',summaries)
