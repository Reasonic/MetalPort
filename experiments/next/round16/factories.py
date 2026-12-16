"""Diagnostic only. Leave all implicit factory placements untouched in the library."""
from run import B,E,OUT,env,Path,sys,subprocess,json
from resident import fixture,contextlib,time,statistics,hashlib

def probe(mode):
    import torch
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    sync=torch.mps.synchronize
    model,x=fixture('swin')
    ctx=contextlib.nullcontext()
    if mode=='TorchDevice':
        import TorchDevice
        model,x=model.cuda(),x.cuda()
    else:
        import metalport
        from metalport.placement import place
        ctx=metalport.enable('mps',root=B/'swin',placement='source')
    with ctx:
        if mode=='source':model,x=place(model.cuda),place(x.cuda)
        assert x.is_mps and all(w.is_mps for w in model.parameters())
        block=next(b for b in model.modules() if hasattr(b,'calculate_mask'))
        def digest(y):
            assert y.is_mps and y.dtype==torch.float32
            return hashlib.sha256(y.cpu().numpy().tobytes()).hexdigest()
        runs=[]
        for i in range(4 if mode=='source' else 1):
            for variant in (['default'] if mode!='source' else (['default','device'] if i%2==0 else ['device','default'])):
                with (torch.device('mps') if variant=='device' else contextlib.nullcontext()):
                    mask=block.calculate_mask(x.shape[-2:])
                    y=model(x)
                    sync()
                    times=[]
                    for _ in range(5):
                        start=time.perf_counter()
                        y=model(x)
                        sync()
                        times.append((time.perf_counter()-start)*1000)
                runs.append(dict(mode=mode,variant=variant,mask_device=mask.device.type,output_sha256=digest(y),
                                 samples_ms=times,median_ms=statistics.median(times)))
    (OUT/('mask-'+mode+'.json')).write_text(json.dumps(runs))

if __name__=='__main__':
    if sys.argv[1:]:probe(sys.argv[1])
    else:
        reference=json.loads((E/'resident.json').read_text())['trials']['swin']['native'][0]['output_sha256']
        rows=[]
        for m in ['source','TorchDevice']:
            p=OUT/('mask-'+m+'.json')
            if not p.exists():subprocess.run([sys.executable,'-B',__file__,m],env=env('swin',m),check=True)
            rows.extend(json.loads(p.read_text()))
        assert all(r['output_sha256']==reference for r in rows)
        for key in ['default','device']:
            ts=[r['median_ms'] for r in rows if r['mode']=='source' and r['variant']==key]
            print(key,ts,statistics.median(ts))
        print('mask devices',sorted(set((r['mode'],r['variant'],r['mask_device']) for r in rows)))
        (E/'factories.json').write_text(json.dumps(rows,indent=2)+'\n')
