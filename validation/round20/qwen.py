"""Probe the extracted forward kernel at every Qwen MLP. This is a transfer fixture."""
from statistics import median
from time import perf_counter
import os
import sys

from run import ROOT, CACHE, HERE, OUT, sha, write, verify


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import metalport

    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    verify()
    weights = ROOT/'.cache/ports/qwen'
    sys.path.insert(0,str(CACHE/'kernels'))
    sync = torch.mps.synchronize
    tokenizer = AutoTokenizer.from_pretrained(weights,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(weights,local_files_only=True,dtype=torch.float32,
                                                attn_implementation='sdpa').to('mps').eval()
    assert all(p.device.type=='mps' for p in model.parameters())
    mlps = [layer.mlp for layer in model.model.layers]
    assert len(mlps)==24
    report = dict(model='Qwen/Qwen2.5-0.5B-Instruct',revision='7ae557604adf67be50417f59c2c2f167def9a775',
                  sha256={p.name:sha(p) for p in weights.iterdir() if p.is_file()},
                  torch=torch.__version__, precision='float32', layers=len(mlps), trials=[])
    prompts = ["How does gravity work?", "Complete the sequence: 2, 3, 5, 7, 11, 13,",
               "Translate to English: เมื่อฝนหยุดตก ท้องฟ้าก็เริ่มสดใสอีกครั้ง"]
    with torch.inference_mode(), metalport.enable('mps',root=CACHE/'kernels',placement='source') as active:
        from _fg_kernel import _fg_kernel
        def translated(self, x):
            gate, up = self.gate_proj(x), self.up_proj(x)
            assert gate.device.type==up.device.type=='mps'
            out = torch.empty_like(gate)
            n = gate.numel()
            _fg_kernel[((n+1023)//1024,)](gate,up,out,n,BLOCK_SIZE=1024,LONG_INDEXING=0,enable_fp_fusion=True)
            return self.down_proj(out)
        def forward(port):
            if port:
                for layer in mlps:
                    layer.forward = translated.__get__(layer)
            try:
                sync()
                start = perf_counter()
                y = model(input_ids=ids,use_cache=False).logits
                sync()
                ms = (perf_counter()-start)*1e3
                assert y.device.type=='mps' and y.dtype==torch.float32
                return y,ms
            finally:
                if port:
                    for layer in mlps:
                        del layer.forward
        assert all('forward' not in vars(layer) for layer in mlps)
        for prompt in prompts:
            ids = tokenizer(prompt,return_tensors='pt').input_ids.to('mps')
            before = active.counts['triton.pointwise/torch']
            ref = forward(False)[0]
            test = forward(True)[0]
            assert torch.isfinite(ref).all() and torch.isfinite(test).all()
            delta = (ref-test).abs()
            row = dict(prompt=prompt,tokens=ids.numel(), max_abs=delta.max().item(),mae=delta.mean().item(),
                       relative_l2=(delta.norm()/ref.norm()).item(),next_ids=[y[0,-1].argmax().item() for y in (ref,test)],
                       top1_agreement=int((ref.argmax(-1)==test.argmax(-1)).sum()),ms=[[],[]])
            for i in range(6):
                for port in [i%2,1-i%2]:
                    y,ms = forward(port)
                    torch.testing.assert_close(y,test if port else ref,rtol=1e-5,atol=1e-5)
                    row['ms'][port].append(ms)
            row['median_ms'] = list(map(median,row['ms']))
            row['kernel_calls'] = active.counts['triton.pointwise/torch']-before
            assert row['kernel_calls']==7*len(mlps)
            report['trials'].append(row)
            print(row,flush=True)
        report['driver_bytes_at_end'] = torch.mps.driver_allocated_memory()
        write(OUT/'qwen.json',report)


if __name__=='__main__':
    main()
