"""Test fresh, repeated and new prompts under equal full-attention conditions."""
import sys,time,json,resource,subprocess,os,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root))
out=root/'outputs/next/video'
out.mkdir(exist_ok=True,parents=True)
prompts=[json.loads((root/'evidence/performance/fastwan-480p.json').read_text())['settings']['prompt'],
 'Macro shot of a honeybee crawling over a sunflower, fine pollen grains on the petals, natural light, slow camera drift',
 'A cyclist in a green jacket rides beside a white picket fence, steady lateral tracking shot in morning sunlight']
def worker(name,round_id):
    import numpy as np
    from wan_trials import mx,torch
    from experiments.next.fastwan import fastwan_session
    torch.set_num_threads(4)
    mx.set_cache_limit(768<<20)
    def sync():torch.mps.synchronize();mx.synchronize()
    sync()
    args=dict(rows=512,heads=1,packed=name!='reference',fence_interval=2 if name=='delay' else 1)
    records=[]
    with fastwan_session(**args) as generate:
        def timed(fn,key):
            def call(*a,**kw):
                sync();start=time.perf_counter()
                val=fn(*a,**kw)
                sync();row[key]=time.perf_counter()-start
                if key=='load_model':
                    row['stored_extra_qkv_bytes']=sum(getattr(b,'_qkv').linear.nbytes for b in val.stack.layers if hasattr(b,'_qkv'))
                if key=='infer':
                    row['latent_sha']=hashlib.sha256(val.cpu().numpy().tobytes()).hexdigest()
                return val
            return call
        for key in ('encode','load_model','load_decoder','infer','decode'):
            setattr(generate,'_'+key,timed(getattr(generate,'_'+key),key))
        for idx,prompt_idx in enumerate([0,0,1,2]):
            seed=[108,108,209,882][idx]
            row=dict(seed=seed,prompt=prompts[prompt_idx],request=idx)
            mx.reset_peak_memory()
            sync();start=time.perf_counter()
            frames,hits=generate(prompts[prompt_idx],width=320,height=192,frames=17,seed=seed)
            sync()
            row.update(seconds=time.perf_counter()-start,hits=hits,mlx_peak=mx.get_peak_memory(),
                mlx_live=mx.get_active_memory(),driver=torch.mps.driver_allocated_memory(),
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,sha=hashlib.sha256(frames.tobytes()).hexdigest())
            assert frames.shape==(17,192,320,3) and frames.std()>1 and len(set(f.tobytes() for f in frames))==17
            if round_id==0:np.save(out/f'{name}-{idx}.npy',frames,allow_pickle=False)
            records.append(row)
            print(name,round_id,idx,round(row['seconds'],3),row['sha'][:9],flush=True)
    (out/f'{name}-{round_id}.json').write_text(json.dumps(dict(config=args,records=records),indent=2))
if __name__=='__main__':
    if sys.argv[1:] and sys.argv[1]=='worker':
        worker(sys.argv[2],int(sys.argv[3]))
    else:
        variants=['reference','packed','delay']
        for i in range(3):
            for name in variants[i:]+variants[:i]:
                if (out/f'{name}-{i}.json').exists():continue
                proc=subprocess.run([sys.executable,'-B',__file__,'worker',name,str(i)],text=True,capture_output=True)
                (out/f'{name}-{i}.log').write_text(proc.stdout+proc.stderr)
                if proc.returncode:raise RuntimeError(proc.stderr[-1150:])
                print(name,i,'complete',flush=True)
