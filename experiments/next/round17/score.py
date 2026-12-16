"""Check actual exported fields, images, placement and matched timing trials."""
from run import *
import numpy as np
import statistics, math
from PIL import Image

def read(p):
    with p.open('rb') as f:
        if p.suffix=='.pfm':
            assert f.readline().strip()==b'Pf'
            w,h=map(int,f.readline().split())
            assert float(f.readline())==-1.
            a=np.fromfile(f,'<f4').reshape(h,w)[::-1]
        elif p.suffix=='.flo':
            assert f.read(4)==b'PIEH'
            w,h=np.fromfile(f,'<i4',2)
            a=np.fromfile(f,'<f4').reshape(h,w,2)
        else:
            a=np.asarray(Image.open(p))
    assert np.isfinite(a).all() and a.std()>0
    return a

def check(k,ref,path):
    tag={'flow':'pred/*.flo','stereo':'pred/*.pfm','s2':'results/*/*.png'}[k]
    files=sorted(ref.glob(tag))
    assert len(files)==len(list(path.glob(tag)))=={'flow':2,'stereo':1,'s2':5}[k]
    if k!='s2':
        previews=sorted(path.glob('pred/*.png'))
        assert len(previews)==len(files)
        for p in previews:read(p)
    result={}
    for p in files:
        q=path/p.relative_to(ref)
        x,y=read(p),read(q)
        assert x.shape==y.shape
        d=np.abs(x.astype(np.float64)-y)
        if k=='flow':d=np.linalg.norm(d,axis=2)
        row=result[p.name]=dict(shape=list(x.shape),sha256=sha(q),mean=float(d.mean()),maximum=float(d.max()),
            p99=float(np.percentile(d,99)),changed=int(np.count_nonzero(d)),values=int(d.size))
        if k=='s2':
            gt=read(B/'s2/testsets/Set5/HR'/(p.stem.split('_')[0]+'.png'))
            assert gt.shape==y.shape
            mse=np.mean((gt[2:-2,2:-2].astype(float)-y[2:-2,2:-2])**2)
            row['gt_psnr_db']=float(10*np.log10(255**2/mse))
        else:
            row['over_one_pixel']=int((d>1).sum())
    return result

def write(name,data):
    raw=json.dumps(data,allow_nan=False,indent=2)+'\n'
    assert all(p not in raw for p in ['/Users/','/private/','/opt/','.cache/'])
    (E/name).write_text(raw)

def cli():
    verify()
    results={}
    for k in cases:
        ref=OUT/'cpu'/k/'cpu'
        results[k]={}
        for group,modes in [('cpu',['cpu']),('initial',['source','dynamic']),('other',competitors),('defaults',competitors)]:
            for mode in modes:
                path=OUT/group/k/mode
                row=json.loads((path/'status.json').read_text())
                results[k][group+'/'+mode]=row
                if 'error' in row:
                    assert mode in competitors and row['exit']!=0
                    continue
                assert row['device']==('cpu' if mode=='cpu' else 'mps') and row['placement']['passes']>0
                assert row['fallback']=='0' or group=='defaults'
                row['quality']=check(k,ref,path)
                if mode=='source':
                    for f,r in row['quality'].items():print(k,f,r['mean'],r['p99'],r['maximum'],r.get('over_one_pixel',r['changed']))
                if mode=='dynamic' or mode in competitors:assert row['quality']==results[k]['initial/source']['quality']
        if k=='s2':
            for m in ['cpu/cpu','initial/source']:
                print(m,'PSNR',np.mean([r['gt_psnr_db'] for r in results[k][m]['quality'].values()]))
    write('cli.json',dict(lock_sha256=sha(HERE/'lock.json'),torch='2.9.1',runtime={p.name:sha(p) for p in sorted((ROOT/'metalport').glob('*.py'))},
       conditions='Initial uses local MetalPort. Other runs use pinned competitors. Implicit fallback disabled except defaults with variable unset and shim first. Weights-only loading.',
       units='Flow Euclidean endpoint error in pixels, disparity absolute error in pixels, RGB absolute channel difference vs native CPU files.',
       results=results))

def timing():
    from bench import order,folder,modes
    records={k:{m:[] for m in modes} for k in cases}
    for i,k,m in order():records[k][m].append(json.loads((folder/f'{k}-{i}-{m}.json').read_text()))
    summary={}
    for k,group in records.items():
        summary[k]={}
        reference=group['native'][0]
        print(k,reference['shape'])
        for m,rows in group.items():
            assert len(rows)==3
            if any('error' in r for r in rows):
                print(m,'error',rows[0].get('error'))
                summary[k][m]={'valid':False}
                continue
            for r in rows:
                assert r['layers']>0 and r['fallback']=='0' and r['dtype']=='torch.float32'
                assert all(r[f]==reference[f] for f in ['layers','shape','input_hashes','output_shape','output_hash']), (k,m)
                assert len(r['samples_ms'])==5 and all(math.isfinite(t) and t>0 for t in r['samples_ms'])
                assert statistics.median(r['samples_ms'])==r['median_ms']
            def med(f):return statistics.median(r[f] for r in rows)
            vals=[r['median_ms'] for r in rows]
            summary[k][m]=dict(valid=True,median_ms=med('median_ms'),range_ms=[min(vals),max(vals)],median_rss_mib=med('rss_bytes')/2**20,
                               setup_s=med('setup_s'))
            print('%12s %.3f [%.2f %.2f] %.2fs %.0f MiB'%(m,med('median_ms'),min(vals),max(vals),med('setup_s'),med('rss_bytes')/2**20))
    write('resident.json',dict(cli_sha256=sha(E/'cli.json'),harness_sha256=sha(HERE/'bench.py'),order=list(order()),
          protocol='FP32 CPU fixture from first flow or stereo pass or third Set5 image. Model and fixture assembled before enabling runtime. Three fresh processes, placement check, two warmups and five synchronized calls. Scoped requests MPS factories around each source forward.',
          summary=summary,trials=records))

if __name__=='__main__':
    cli()
    if 'timing' in sys.argv:timing()
