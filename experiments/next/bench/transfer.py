"""Compare exact packed QKV and optional precision changes on two independent models."""
import sys,time,json,statistics,resource,gc
from pathlib import Path
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root))
import numpy as np
from text_mlx import TextMLX,KV,Linear,mx
from experiments.next.projections import PackedProjections
from tokenizers import Tokenizer

class Group:
    def __init__(self,proj):
        self.proj=proj
        self.source=None
        self.outputs=None
    def bind(self,i):
        def run(x):
            if i==0:
                assert self.outputs is None
                self.source=x
                self.outputs=self.proj(x)
            assert self.source is x
            y=self.outputs[i]
            if i==len(self.outputs)-1:
                self.outputs=None
                self.source=None
            return y
        return run

class Activation8:
    """Symmetric fake quantization for accuracy only. Matmul receives dequantized FP16."""
    def __init__(self,op):self.op=op
    def __call__(self,x):
        a=x.astype(mx.float32)
        scale=mx.maximum(mx.max(mx.abs(a),axis=-1,keepdims=True)/127,1e-10)
        return self.op((mx.clip(mx.round(a/scale),-127,127)*scale).astype(x.dtype))

def configure(model,variant):
    extra=0
    if variant=='weight8':
        for k,layer in list(model.linear.items()):
            if any(tag in k for tag in ('intermediate.dense','mlp.')):
                model.linear[k]=Linear(layer.params[0],layer.bias,bits=8)
    if variant=='fake8':
        for k,layer in list(model.linear.items()):model.linear[k]=Activation8(layer)
    if variant in ['packed','packed8']:
        for name in list(model.linear):
            for keys in [('query','key','value'),('q_proj','k_proj','v_proj')]:
                if name.endswith('.'+keys[0]):
                    names=[name.rsplit('.',1)[0]+'.'+k for k in keys]
                    group=Group(PackedProjections(mx,*(model.linear[k] for k in names)))
                    extra+=group.proj.linear.nbytes
                    for index,k in enumerate(names):model.linear[k]=group.bind(index)
    return extra

def measure(task):
    folder=root/'.cache/ports'/task
    tokenizer=Tokenizer.from_file(str(folder/'tokenizer.json'))
    texts=['Wind moves through the tall grass.','A narrow sailboat crosses the water as ripples spread behind it. '*6,
          'Write a short sentence about a honeybee landing on a sunflower.']
    if task=='qwen':texts=['<|im_start|>user\n'+s+'<|im_end|>\n<|im_start|>assistant\n' for s in texts]
    fixtures=[]
    for s in texts:
        ids=mx.array([tokenizer.encode(s).ids],dtype=mx.int32)
        fixtures.append(dict(input_ids=ids,attention_mask=mx.ones(ids.shape,dtype=mx.int32)))
    results={}
    for bits,variants in [(16,['base','packed','weight8']),(8,['base8','packed8','fake8'])]:
        configs={}
        for var in variants:
            model=TextMLX(folder,bits)
            joined=configure(model,var)
            configs[var]=model
            results[var]=dict(packed_bytes=joined,trials=[])
        mx.clear_cache()
        for idx,data in enumerate(fixtures):
            def run(k):
                net=configs[k]
                if task=='minilm':return net.embed(data)
                return net.logits(data['input_ids'],[KV(data['input_ids'].shape[1]) for _ in range(net.cfg['num_hidden_layers'])])
            def timed(k):
                mx.synchronize()
                start=time.perf_counter()
                value=run(k)
                mx.eval(value)
                mx.synchronize()
                return value,(time.perf_counter()-start)*1000
            reference=out/f'{task}-{idx}.npy'
            for var in variants:
                value,cold=timed(var)
                y=np.array(value).astype(float)
                assert np.isfinite(y).all()
                if var=='base':np.save(reference,y,allow_pickle=False)
                ref=np.load(reference,allow_pickle=False)
                row=dict(length=data['input_ids'].shape[1],first_ms=cold,relative_l2=float(np.linalg.norm(y-ref)/np.linalg.norm(ref)),
                         max_abs=float(np.abs(y-ref).max()),identical=bool(np.array_equal(y,ref)),warm_ms=[])
                if task=='qwen':
                    row['same_top']=bool(y.argmax()==ref.argmax())
                    gen=np.array(configs[var].generate(data))
                    if var=='base':np.save(out/f'gen-{idx}.npy',gen,allow_pickle=False)
                    row['greedy_match']=bool(np.array_equal(gen,np.load(out/f'gen-{idx}.npy',allow_pickle=False)))
                if var=='base8':qref=y
                if var=='packed8':row['matches_w8a16']=bool(np.array_equal(y,qref))
                results[var]['trials'].append(row)
                timed(var)
            for i in range(12):
                j=(i+idx)%3
                order=variants[j:]+variants[:j]
                for var in order if i%2 else reversed(order):
                    value,t=timed(var)
                    results[var]['trials'][-1]['warm_ms'].append(t)
            for var in variants:
                row=results[var]['trials'][-1]
                row['median_ms']=statistics.median(row['warm_ms'])
        del model,configs
        gc.collect()
        mx.clear_cache()
    return results

out=root/'outputs/next/transfer'
out.mkdir(exist_ok=True,parents=True)
assert mx.default_device()==mx.gpu
for task in ['minilm','qwen']:
    dest=root/f'evidence/next/{task}-transfer.json'
    if dest.exists():continue
    report=measure(task)
    dest.write_text(json.dumps(report,indent=2,allow_nan=False))
    for k,v in report.items():print(task,k,[(round(t['median_ms'],3),round(t['relative_l2'],6),t.get('greedy_match')) for t in v['trials']],flush=True)
