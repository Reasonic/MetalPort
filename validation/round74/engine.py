"""Local Qwen generation using the actual vLLM Metal engine. No HTTP server."""
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round74'


def run(mode):
    assert mode in ('native','source','dynamic','auto','defaults','precision') and os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    base=json.loads((ROOT/'evidence/round52/results.json').read_bytes())['qwen-source']
    path=ROOT/'.cache/ports/qwen'
    with (path/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==base['sha256']
    start=perf_counter()
    from vllm import LLM,SamplingParams
    from vllm.platforms import current_platform
    import mlx.core as mx
    assert type(current_platform).__module__.startswith('vllm_metal')
    assert mx.default_device().type==mx.gpu
    if mode not in ('source','dynamic'):
        scope=nullcontext()
    else:
        import metalport
        scope=metalport.enable('mps',root=Path(__file__).resolve().parent,placement=mode)
    with scope as ctx:
        imported=perf_counter()-start
        start=perf_counter()
        llm=LLM(model=str(path),max_model_len=128,max_num_seqs=1,max_num_batched_tokens=128,
                gpu_memory_utilization=.18,enforce_eager=True,enable_prefix_caching=False,
                seed=42,dtype='auto' if mode in ('auto','defaults') else 'float32',
                generation_config='auto' if mode in ('auto','precision') else 'vllm',
                trust_remote_code=False,disable_log_stats=True)
        mx.synchronize()
        setup=perf_counter()-start
        prompt={'prompt_token_ids':base['prompt']}
        params=SamplingParams(temperature=0.,max_tokens=8,ignore_eos=True)
        samples=[]
        for i in range(7):
            mx.synchronize()
            t=perf_counter()
            result=llm.generate([prompt],params,use_tqdm=False)[0]
            mx.synchronize()
            samples.append(1000*(perf_counter()-t))
            tokens=list(result.outputs[0].token_ids)
            assert result.finished and len(tokens)==8
            if not i:
                first=tokens
            assert tokens==first
            if mode in ('native','source','dynamic'):
                assert tokens==base['generated'],tokens
        return dict(mode=mode,match=tokens==base['generated'],configured_dtype=str(llm.llm_engine.model_config.dtype),platform=type(current_platform).__module__,tokens=tokens,weight=base['sha256'],
            versions={key:importlib.metadata.version(key) for key in ['vllm','vllm-metal','torch','mlx','mlx-lm']},
            import_s=imported,setup_s=setup,first_ms=samples[0],warm_ms=samples[1:],
            median_ms=median(samples[1:]),calls=dict(ctx.counts) if ctx else {})


if __name__=='__main__':
    r=run(sys.argv[1])
    print(r,flush=True)
    (OUT/f'{sys.argv[1]}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
