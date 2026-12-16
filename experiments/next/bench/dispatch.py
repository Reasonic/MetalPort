"""Exercise policy fallback and candidate on real MLX arrays. No persistent approval."""
from dense import root,mx,rotary,sample,json,race
from experiments.next.norm_rope import prepared,dispatch
from experiments.next.policy import Trial
from dataclasses import asdict
def run():
    path=root/'evidence/next/policy.json'
    x=sample((1,4096,1536))
    w=sample((1536,))
    t=mx.random.normal((1,4096,1,64))
    c,s=mx.cos(t),mx.sin(t)
    args=(x,w,c,s)
    arrays,key=prepared(mx,*args)
    assert key
    def reference():return rotary(mx.fast.rms_norm(x,w,1e-6).reshape(1,4096,12,128),c,s)
    trial=Trial(key,(),(),False,False,0,False)
    def call(mode):
        y,route=dispatch(mx,args,reference,mode=mode,trial=trial)
        return y,route
    routes={mode:call(mode)[1] for mode in ('strict','optimized','experimental')}
    assert routes=={'strict':'strict','optimized':'insufficient evidence','experimental':'candidate'}
    mx.eval(*arrays)
    results=race(dict(ref=reference,experimental=lambda:call('experimental')[0]),8)
    assert results['experimental']['max_abs']==0
    path.write_text(json.dumps(dict(key=asdict(key),routes=routes,results=results),indent=2))
if __name__=='__main__':run()
