"""Held-out original Wan 2.1. Three test noise levels, no classifier-free guidance."""
from exact import root,candidate,torch,session,json,np,mx,encode,release,TinyDecoder,latent_shape,compare,time
from wan_video import transformer
def run():
    dest=root/'evidence/next/wan-control.json'
    if dest.exists():return
    torch.set_num_threads(4)
    mx.set_cache_limit(768<<20)
    context=encode(['A hummingbird hovers over lavender blossoms in a breeze, fine feather detail.']).half()
    release()
    net=transformer(torch.float16,'mlx')
    layers=net.stack.layers
    net.stack.chunk_rows=1024
    net.stack.head_chunk=1
    decoder=TinyDecoder()
    shape=latent_shape(256,192,17)
    z=torch.randn(shape,generator=torch.Generator().manual_seed(779)).to('mps')
    results=[]
    def sync():mx.synchronize();torch.mps.synchronize()
    for i,ts in enumerate([965,590,210]):
        refs=[]
        for name in (['control','fused'] if i%2==0 else ['fused','control']):
            net.stack.layers=layers if name=='control' else [candidate(b,name) for b in layers]
            with net.predictor(context) as predict:
                sync();mx.reset_peak_memory()
                t=time.perf_counter()
                v=predict(z,torch.tensor(ts,device='mps')).float()
                sync();elapsed=time.perf_counter()-t
                assert v.is_mps and torch.isfinite(v).all()
                refs.append((v.cpu().numpy(),decoder.decode(z-v*(ts/1000))))
                row=dict(name=name,level=ts,seconds=elapsed,peak=mx.get_peak_memory())
                results.append(row)
        a,b=refs
        row.update(prediction_exact=bool(np.array_equal(a[0],b[0])),**compare(a[1],b[1]))
        print(ts,row,flush=True)
    dest.write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    with session('mps'):run()
