"""Re-run the prior nineteen unchanged projects in isolated processes, preserving baselines."""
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
        demo.launch(name,runtime_mode,'mps','after-kernels')
        d=demo.logs/'after-kernels'/name/(runtime_mode+'-mps')
        assert json.loads((d/'status.json').read_text())['exit']==0
        out={'raft':'cones.npy','rest':'GoPro/portrait.png','craft':'project/result/res_english.txt'}[name]
        baseline=demo.logs/'vnext'/name/(runtime_mode+'-mps')/out
        assert sha(d/out)==sha(baseline)
        checks[('dynamic' if runtime_mode=='next' else 'source')+'/'+name]=sha(d/out)
demo.verify()
assert len(checks)==18
old=json.loads((ROOT/'evidence/round15/regression.json').read_text())
assert old==checks
earlier=ROOT/'experiments/next/round15'
subprocess.run([sys.executable,'-B',earlier/'run.py','after-kernels','gpu'],check=True)
prev=json.loads((ROOT/'evidence/round15/validation.json').read_text())
for name,model in prev.items():
    for placement in ['source','dynamic']:
        path=ROOT/'outputs/round15/after-kernels'/name/(placement+'-mps')
        assert json.loads((path/'status.json').read_text())['exit']==0
        obs=json.loads((path/'observed.json').read_text())
        assert obs['device']=='mps' and obs['fallback']=='0' and obs['placement']
        hashes=model['final'][placement]['output_hashes']
        assert hashes and all(sha(path/f)==h for f,h in hashes.items())
        checks[placement+'/'+name]=hashes
assert checks==json.loads((ROOT/'evidence/round16/regression.json').read_text())
import importlib.util
for rnd,names in [(16,['yolo','sam','swin']),(17,['flow','stereo','s2'])]:
    spec=importlib.util.spec_from_file_location('harness',ROOT/f'experiments/next/round{rnd}/run.py')
    suite=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(suite)
    if rnd==16:suite.lock()
    else:suite.verify()
    for k in names:
        for mode in ['dynamic','source']:
            before=suite.OUT/('final' if rnd==16 else 'initial')/k/mode
            if rnd==16:suite.launch('after-kernels',k,mode)
            else:suite.launch(k,mode,'after-kernels')
            path=suite.OUT/'after-kernels'/k/mode
            row=json.loads((path/'status.json').read_text())
            assert row['exit']==0 and row['fallback']=='0' and row['device']=='mps' and row['placement']
            def artifacts(parent):
                return {p.name:sha(p) for p in sorted(parent.rglob('*')) if p.suffix in
                        ('.avi','.png','.csv','.flo','.pfm','.npy')}
            saved=artifacts(before)
            assert saved and saved==artifacts(path),(k,mode)
            checks[mode+'/'+k]=saved
assert len(checks)==38
(ROOT/'evidence/round18/regression.json').write_text(json.dumps(checks,indent=2)+'\n')
print('All 38 original project and placement checks matched saved artifact hashes.')
