import torch
x=torch.empty(500000,device='mps')
for name in ['memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved','memory_stats','reset_peak_memory_stats']:
    try:
        v=getattr(torch.accelerator,name)()
        print(name, {k:v[k] for k in v if v[k]} if isinstance(v,dict) else v,flush=True)
    except Exception as e:
        print(name,type(e).__name__,str(e)[:120])
print(torch.mps.current_allocated_memory())
