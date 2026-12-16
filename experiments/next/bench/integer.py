"""Local signed W8A8 Metal projection experiment. Per-row FP32 scale and INT32 sums."""
from dense import mx,race,root
from text_mlx import TextMLX,KV
from tokenizers import Tokenizer
import json,numpy as np

def quant(x):
    x=x.astype(mx.float32)
    s=mx.maximum(mx.max(mx.abs(x),axis=-1,keepdims=True)/127,1e-10)
    return mx.clip(mx.round(x/s),-127,127).astype(mx.int8),s

def evaluate(task,x,op):
    w=op.params[0]
    b=op.bias
    rows=x.size//w.shape[1]
    n,k=w.shape
    assert x.shape==(1,rows,k) and k%128==0 and k<65536 and b is not None
    weight,sw=quant(w)
    mx.eval(x,weight,sw)
    kernel=mx.fast.metal_kernel(name='signed_projection',input_names=['a','b','sa','sb','bias'],output_names=['y'],source="""
        uint gid=thread_position_in_grid.x/32;
        uint row=gid/N,col=gid%N;
        int value=0;
        for(uint i=4*thread_index_in_simdgroup;i<K;i+=128){
            int4 u=int4(*reinterpret_cast<device const char4*>(a+K*row+i));
            int4 v=int4(*reinterpret_cast<device const char4*>(b+K*col+i));
            int4 p=u*v;
            value+=p.x+p.y+p.z+p.w;
        }
        value=simd_sum(value);
        if(thread_index_in_simdgroup==0)y[gid]=half(float(value)*sa[row]*sb[col]+float(bias[col]));
    """)
    def candidate():
        a,sa=quant(x)
        return kernel(inputs=[a,weight,sa,sw,b],template=[('N',n),('K',k)],grid=(32*rows*n,1,1),
                      threadgroup=(256,1,1),output_shapes=[(1,rows,n)],output_dtypes=[x.dtype])[0]
    a,sa=quant(x)
    expected=(np.array(a).astype(np.int32)@np.array(weight).astype(np.int32).T).astype(np.float32)
    expected=expected*np.array(sa)*np.array(sw).T+np.array(b)
    y=np.array(candidate())
    diff=float(np.max(abs(y.astype(float)-expected.astype(np.float16))))
    assert np.allclose(y,expected,atol=.001,rtol=.001)
    report=race(dict(ref=lambda:op(x),signed8=candidate,
                     mxfp8=lambda:mx.qqmm(x,w,bits=8,mode='mxfp8')+b),12)
    return dict(shape=[rows,n,k],op=task,max_vs_numpy_int32=diff,measurements=report)

def run(task):
    folder=root/'.cache/ports'/task
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    ids=mx.array([tok.encode('The sailboat crosses the lake in a gust of wind. '*5).ids])
    model=TextMLX(folder,16)
    key='encoder.layer.0.attention.self.query' if task=='minilm' else 'model.layers.0.self_attn.q_proj'
    op=model.linear[key]
    inputs=[]
    def capture(x):
        inputs.append(x)
        return op(x)
    model.linear[key]=capture
    if task=='minilm':y=model.embed(dict(input_ids=ids,attention_mask=mx.ones_like(ids)))
    else:y=model.logits(ids,[KV(ids.size) for _ in range(model.cfg['num_hidden_layers'])])
    mx.eval(y)
    return evaluate(key,inputs[0],op)
if __name__=='__main__':
    dest=root/'evidence/next/integer.json'
    if not dest.exists():dest.write_text(json.dumps({key:run(key) for key in ['minilm','qwen']},indent=2))
