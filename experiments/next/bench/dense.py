"""Interleaved Dense MLX, custom Metal 4, fused norm and mixed precision checks."""
import json,time,sys,statistics
from pathlib import Path
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root))
from wan_mlx import mx,rotary,head_major_chunks,full_attention_by_head
from experiments.dense128 import pack,full
mx.set_cache_limit(768<<20)
assert mx.default_device()==mx.gpu
mx.random.seed(108)
def sample(shape):
    return mx.random.normal(shape,dtype=mx.float16)
def race(fns,reps=6):
    def call(fn):
        mx.synchronize()
        mx.reset_peak_memory()
        t=time.perf_counter()
        y=fn()
        mx.eval(y)
        mx.synchronize()
        return y,(time.perf_counter()-t)*1000,mx.get_peak_memory()
    cases={}
    for key,fn in fns.items():
        row=cases[key]={}
        try:
            y,cold,peak=call(fn)
            if key=='ref':ref=y
            assert y.shape==ref.shape and y.dtype==ref.dtype and mx.isfinite(y).all().item()
            d=y.astype(mx.float32)-ref.astype(mx.float32)
            row.update(first_ms=cold,peak_bytes=peak,max_abs=mx.max(mx.abs(d)).item(),
                       relative_l2=mx.sqrt(mx.sum(d*d)/mx.sum(ref.astype(mx.float32)**2)).item())
            call(fn)
            row['samples']=[]
        except Exception as e:
            row['error']=str(e)[:500]
            print(key,row['error'],flush=True)
    order=[k for k,x in cases.items() if 'samples' in x]
    for i in range(reps):
        j=i%len(order)
        seq=order[j:]+order[:j]
        for key in seq if i%2==0 else reversed(seq):
            y,t,peak=call(fns[key])
            cases[key]['samples'].append(t)
            del y
    for key in order:cases[key]['median_ms']=statistics.median(cases[key]['samples'])
    print({k:(round(cases[k]['median_ms'],3),round(cases[k]['relative_l2'],6)) for k in order},flush=True)
    return cases

def fusion(rows,h,d):
    x=sample((1,rows,h*d))
    w=sample((h*d,))
    angle=mx.random.normal((1,rows,1,d//2))
    cos,sin=mx.cos(angle),mx.sin(angle)
    mx.eval(x,w,cos,sin)
    def base(x,w,c,s):
        return rotary(mx.fast.rms_norm(x,w,1e-6).reshape(1,rows,h,d),c,s)
    compiled=mx.compile(base)
    from fusion import norm_rotate, rounded
    def custom():return norm_rotate(x,w,cos,sin)
    return race(dict(ref=lambda:base(x,w,cos,sin),compile=lambda:compiled(x,w,cos,sin),metal=custom, rounded=lambda:rounded(x,w,cos,sin)),12)

def dense(n,r,h,d):
    q,k,v=[sample((1,t,h,d)) for t in (r,n,n)]
    keys,vals=head_major_chunks([k]),head_major_chunks([v])
    mx.eval(q,k,v,keys,vals)
    def call(g,tile):
        return mx.concatenate([full_attention_by_head(q[:,j:j+tile],keys,vals,g) for j in range(0,r,tile)],axis=1)
    fns={'ref':lambda:call(1,r)}
    for g in sorted({2,4,h}):
        fns[f'heads{g}']=lambda g=g:call(g,r)
    for tile in [512,2048]:
        if tile<r:fns[f'tile{tile}']=lambda tile=tile:call(1,tile)
    def mixed():
        return full_attention_by_head(q.astype(mx.bfloat16),keys.astype(mx.bfloat16),vals.astype(mx.bfloat16),1).astype(mx.float16)
    fns['bf16']=mixed
    if d==128:
        for block in (32,64):
            packed=pack(k,v,block)
            mx.eval(*packed)
            fns[f'nax{block}']=lambda p=packed,b=block:full(q,p,b,4,True,True)
    return race(fns)
if __name__=='__main__':
    dest=root/'evidence/next/dense.json'
    data=json.loads(dest.read_text()) if dest.exists() else {}
    for fn,shapes in [(fusion,[(128,12,64),(4096,12,128),(8192,12,128)]),
                      (dense,[(512,512,8,64),(4096,4096,12,128),(32760,2048,12,128),(32760,8192,12,128)])]:
        for dims in shapes:
            tag=fn.__name__+str(dims)
            if tag not in data:
                print(tag,flush=True)
                data[tag]=fn(*dims)
                dest.write_text(json.dumps(data,indent=2,allow_nan=False))
