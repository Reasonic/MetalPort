"""Re-run the prior nine unchanged projects in isolated processes, preserving baselines."""
from run import ROOT,OUT,sys,subprocess,os,sha,json
import zipfile
sys.path.insert(0,str(ROOT/'experiments/next/bench'))
import demo
os.chdir(ROOT)
runtime=OUT/'tree.zip'
with zipfile.ZipFile(runtime,'w') as z:
    for path in sorted((ROOT/'metalport').iterdir()):
        if path.suffix in ('.py','.metal','.cu'):z.write(path,path.relative_to(ROOT))
checks={}
for mode in ['dynamic','source']:
    dst=OUT/('six-'+mode)
    if not (dst/'results.json').exists():
        subprocess.run([sys.executable,'-B','validate_real.py','--device','mps','--placement',mode,'--wheel',runtime,'--out',dst]+
                      (['--tune-metal'] if mode=='source' else []),check=True)
    source=ROOT/'outputs/next'/dst.name
    for f in source.iterdir():
        if f.suffix in ('.flo','.png','.txt'):
            assert sha(dst/f.name)==sha(f),f.name
            checks[f'{mode}/{f.stem}']=sha(f)
    assert len([k for k in checks if k.startswith(mode+'/')])==6
demo.verify()
for name in ['raft','rest','craft']:
    for runtime_mode in ['next','next-source']:
        demo.launch(name,runtime_mode,'mps','after-storage')
        d=demo.logs/'after-storage'/name/(runtime_mode+'-mps')
        assert json.loads((d/'status.json').read_text())['exit']==0
        out={'raft':'cones.npy','rest':'GoPro/portrait.png','craft':'project/result/res_english.txt'}[name]
        baseline=demo.logs/'vnext'/name/(runtime_mode+'-mps')/out
        assert sha(d/out)==sha(baseline)
        checks[('dynamic' if runtime_mode=='next' else 'source')+'/'+name]=sha(d/out)
demo.verify()
assert len(checks)==18
(ROOT/'evidence/round15/regression.json').write_text(json.dumps(checks,indent=2)+'\n')
