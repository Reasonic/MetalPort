"""Time the pretrained networks separately from the unchanged CLI checks."""
from run import ROOT,OUT,B,models,sys,os,json,subprocess,time
import statistics
def fixture(name, *, cpu_mean=False):
    import torch,numpy as np
    from PIL import Image
    def load(path):return torch.load(path,map_location='cpu',weights_only=True)
    def img(f):return torch.from_numpy(np.array(Image.open(f).convert('RGB'))).float().permute(2,0,1)/255
    if name=='melgan':
        from model.generator import Generator
        model=Generator(80)
        model.load_state_dict(load(B/'melgan.pt')['model_g'])
        model.eval(inference=False)
        x=load(B/'mel/speech0.mel').unsqueeze(0)
        def call(m,x):return m.inference(x)
    elif name=='dce':
        from model import enhance_net_nopool
        model=enhance_net_nopool()
        model.load_state_dict(load(B/'Zero-DCE/Zero-DCE_code/snapshots/Epoch99.pth'))
        model.eval()
        x=img(B/'Zero-DCE/Zero-DCE_code/data/test_data/DICM/01.jpg').unsqueeze(0)
        def call(m,x):return m(x)[1]
    elif name=='retina':
        from models.retinaface import RetinaFace
        from data import cfg_mnet
        import cv2
        model=RetinaFace(cfg=cfg_mnet,phase='test')
        model.load_state_dict(load('weights/Alignment_RetinaFace.pth'))
        model.eval()
        x=torch.from_numpy(cv2.imread('curve/test.jpg').astype(np.float32))
        mean=torch.from_numpy(np.array([104,117,123],dtype=np.int64)) if cpu_mean else torch.tensor([104,117,123])
        x=(x-mean).permute(2,0,1).unsqueeze(0)
        def call(m,x):return m(x)
    else:
        from model import MattingNetwork
        model=MattingNetwork('mobilenetv3').eval()
        model.load_state_dict(load(B/'rvm.pth'))
        x=torch.stack([img(f) for f in sorted((B/'frames').glob('*.png'))])[None]
        def call(m,x):
            rec=[None]*4
            outputs=[]
            for chunk in x.split(3,dim=1):
                fg,alpha,*rec=m(chunk,*rec,1.)
                outputs.extend((fg,alpha))
            return outputs
    return model,x,call

def measure(name):
    import torch,numpy as np
    from PIL import Image
    sys.path[:0]=[str(B/models[name][0]),str(B/'deps'),str(ROOT)]
    import metalport
    torch.set_num_threads(4)
    assert torch.backends.mps.is_available() and os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.set_grad_enabled(False)
    model,x,call=fixture(name)
    import copy
    runners={}
    result=dict(shape=list(x.shape),trials={'cpu':[],'mps':[]})
    for device in ('cpu','mps'):
        net=copy.deepcopy(model)
        with metalport.enable(device):
            net=net.cuda()
            sample=x.cuda()
        assert sample.device.type==device and all(p.device.type==device for p in net.parameters())
        if name=='rvm':net=torch.jit.freeze(torch.jit.script(net))
        runners[device]=net,sample
    def run(device):
        def sync():
            if device=='mps':torch.mps.synchronize()
        sync()
        t=time.perf_counter()
        y=call(*runners[device])
        sync()
        elapsed=(time.perf_counter()-t)*1000
        if torch.is_tensor(y):y=[y]
        assert all(t.device.type==device for t in y)
        return elapsed,y
    outputs={}
    for device in runners:
        for _ in range(3):_,y=run(device)
        outputs[device]=np.concatenate([t.cpu().float().numpy().reshape(-1) for t in y])
    a,b=outputs.values()
    assert np.isfinite(a).all() and np.isfinite(b).all()
    result.update(max_abs=float(abs(a-b).max()),rel_l2=float(np.linalg.norm(a-b)/np.linalg.norm(a)))
    assert result['rel_l2']<.001
    for i in range(12):
        for device in (['cpu','mps'] if i%2==0 else ['mps','cpu']):
            ms,y=run(device)
            result['trials'][device].append(ms)
            del y
    result['median_ms']={k:statistics.median(v) for k,v in result['trials'].items()}
    return result
if __name__=='__main__':
    if sys.argv[1:]:
        key=sys.argv[1]
        r=measure(key)
        (OUT/(key+'-time.json')).write_text(json.dumps(r,indent=2))
        print(key,r['median_ms'],r['rel_l2'],flush=True)
    else:
        records={}
        for k in models:
            p=OUT/(k+'-time.json')
            if not p.exists():
                subprocess.run([sys.executable,'-B',__file__,k],cwd=B/models[k][0],
                    env=dict(os.environ,PYTORCH_ENABLE_MPS_FALLBACK='0',TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',
                             OMP_NUM_THREADS='4',VECLIB_MAXIMUM_THREADS='4',MPLCONFIGDIR=str(B/'mpl')),check=True)
            records[k]=json.loads(p.read_text())
        (ROOT/'evidence/round15/resident.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
