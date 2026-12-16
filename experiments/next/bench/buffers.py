"""Fixed-capacity MLX KV history versus concatenation. No in-place guarantee."""
from video import root
from text_mlx import TextMLX,KV,mx
from tokenizers import Tokenizer
from unittest.mock import patch
import statistics,json,time

class Fixed(KV):
    def append(self,k,v):
        if (k.ndim!=4 or min(k.shape)<1 or k.shape!=v.shape or k.dtype!=v.dtype
                or self.length+k.shape[2]>self.capacity):
            raise ValueError("Invalid history")
        shape=(*k.shape[:2],self.capacity,k.shape[3])
        if not self.length:
            self.k,self.v=mx.zeros(shape,k.dtype),mx.zeros(shape,k.dtype)
        if self.k.shape!=shape or k.dtype!=self.k.dtype:raise ValueError("KV layout changed")
        pos=mx.array([self.length],dtype=mx.int32)
        self.k=mx.slice_update(self.k,k,pos,axes=(2,))
        self.v=mx.slice_update(self.v,v,pos,axes=(2,))
        self.length+=k.shape[2]
        return self.k[:,:,:self.length],self.v[:,:,:self.length]
def main():
    dest=root/'evidence/next/buffers.json'
    if dest.exists():return
    folder=root/'.cache/ports/qwen'
    tokenizer=Tokenizer.from_file(str(folder/'tokenizer.json'))
    model=TextMLX(folder,16)
    report={}
    for n in [1,24]:
        text='<|im_start|>user\n'+'Wind moves through the tall grass. '*n+'Describe this in detail.<|im_end|>\n<|im_start|>assistant\n'
        data={'input_ids':mx.array([tokenizer.encode(text).ids])}
        rows=report[str(data['input_ids'].shape[-1])]={'base':[],'fixed':[]}
        for i in range(7):
            for name in (('base','fixed') if i%2==0 else ('fixed','base')):
                with patch('text_mlx.KV',KV if name=='base' else Fixed):
                    mx.synchronize();mx.reset_peak_memory();start=time.perf_counter()
                    y=model.generate(data)
                    mx.eval(y);mx.synchronize()
                    ms=(time.perf_counter()-start)*1000
                    if i==0 and name=='base':ref=y.tolist()
                    rows[name].append(dict(ms=ms,same=y.tolist()==ref,tokens=y.size,peak=mx.get_peak_memory()))
        print(n,[(name,round(statistics.median(r['ms'] for r in run[1:]),2),all(r['same'] for r in run)) for name,run in rows.items()],flush=True)
    dest.write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
