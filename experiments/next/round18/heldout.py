"""Check fresh, equal-batch and equal-prefix generation and report any divergence."""
from run import *
import numpy as np
texts=['When water freezes, it turns into','In the night sky, the brightest stars']

def worker(k,device,path):
    import torch,bench
    from transformers import AutoTokenizer
    from contextlib import nullcontext
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    tokenizer=AutoTokenizer.from_pretrained('EleutherAI/gpt-neox-20b',local_files_only=True)
    ctx=nullcontext()
    if device=='mps':
        import metalport
        from metalport.placement import place
        ctx=metalport.enable('mps',root=project(k),placement='source')
    with ctx as rt:
        net,_,call=bench.fixture(k,device=='mps',torch.float16 if device=='mps' else torch.float32)
        if device=='mps':net=place(net.cuda)
        data={}
        for text in texts:
            x=tokenizer(text,return_tensors='pt').input_ids.to(device)
            logits=call(net,x)
            assert logits.device.type==device and torch.isfinite(logits).all()
            top=logits.float().cpu().topk(2,dim=-1)
            data[text]=dict(ids=top.indices[:,0].tolist(),margin=(top.values[:,0]-top.values[:,1]).tolist())
        if device=='mps':assert rt.counts['state_update/metal']>0 and rt.counts['gated_scan/metal']>0
        path.write_text(json.dumps(data,allow_nan=False))

if __name__=='__main__':
    if sys.argv[1]=='worker':worker(sys.argv[2],sys.argv[3],Path(sys.argv[4]))
    else:
        summary={}
        for k in cases[1:]:
            summary[k]={}
            for device in ['cpu','mps']:
                p=OUT/f'held-{k}-{device}.json'
                if not p.exists():
                    cfg=env(k,'source','held')
                    if device=='cpu':
                        cfg['PYTHONPATH']=os.pathsep.join(x for x in cfg['PYTHONPATH'].split(os.pathsep) if x!=str(project(k)))
                    subprocess.run([sys.executable,'-B',__file__,'worker',k,device,p],cwd=B,env=cfg,check=True)
                summary[k][device]=json.loads(p.read_text())
            for text in texts:
                a,b=[summary[k][d][text]['ids'] for d in ('cpu','mps')]
                print(k,text,a,b,a==b,flush=True)
        (E/'heldout.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
