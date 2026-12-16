"""One held-out long-shape check against saved full-attention controls."""
from exact import candidate,root,torch,session,json,np,hashlib
import fastwan_long as driver
from unittest.mock import patch
from pathlib import Path
from wan_trials import fastwan
def load(**kwargs):
    net=fastwan(**kwargs)
    net.stack.layers=[candidate(b,'fused') for b in net.stack.layers]
    return net
def main():
    name='next-fused-480'
    ref='paired-mp-2'
    baseline=json.loads(Path('outputs',ref+'.json').read_text())
    opts=['--tiny','--name',name,'--frames','81','--head-chunk','1','--kv-stride','1',
          '--prompt',baseline['settings']['prompt'],'--width','832','--height','480','--fps','16','--seed','108']
    meta=Path('outputs',name+'.json')
    if not meta.exists() or 'encoded' not in json.loads(meta.read_text()):
        if meta.exists():opts.append('--resume')
        torch.set_num_threads(4)
        with session('mps'),patch.object(driver,'fastwan',load):
            driver.run(driver.parse_args(opts))
    data=json.loads(meta.read_text())
    assert data['settings']==baseline['settings'] and data['attention']==baseline['attention']
    data['against']=ref
    data['step_checks']={}
    for step in ['1000','757','522']:
        a,b=(np.load(root/'.cache/ports'/k/(step+'.npy')) for k in [ref,name])
        data['step_checks'][step]=dict(identical=bool(np.array_equal(a,b)),relative_l2=float(np.linalg.norm(a-b)/np.linalg.norm(a)),
            max_abs=float(abs(a-b).max()))
    orig,actual=(hashlib.sha256(Path('outputs',k+'.mp4').read_bytes()).hexdigest() for k in [ref,name])
    data.update(same_file=orig==actual,sha=actual,reference_sha=orig)
    (root/'evidence/next/long.json').write_text(json.dumps(data,indent=2))
    print(data['step_checks'],data['same_file'],data['denoise_seconds'],flush=True)
if __name__=='__main__':main()
