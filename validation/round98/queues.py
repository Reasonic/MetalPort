import gc,json,os,sys,weakref
from pathlib import Path
from statistics import median
from time import perf_counter
import torch
import metalport
from metalport.runtime import Unsupported

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).parent/'callers'
sys.path.insert(0,str(HERE))


def denied(fn):
    try:
        fn()
    except Unsupported:
        return
    raise AssertionError('expected rejection')


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    start=perf_counter()
    with metalport.enable('mps',root=HERE,placement=mode,native_streams=True) as ctx:
        import streams98 as api
        a,b,default=api.make()
        assert len({q._pointer for q in (a,b,default)})==3 and api.current() is default
        denied(lambda:ctx.new_stream(priority=1))
        denied(lambda:ctx.new_stream(device=1))
        denied(lambda:a.wait_stream(object()))
        try:
            with api.use(a):
                assert api.current() is a
                with api.use(b):
                    assert api.current() is b
                    raise ValueError('unwind')
        except ValueError:
            pass
        assert api.current() is default
        def snapshot():
            counts,live,pool,peak,high=api.stats()
            assert live==torch.mps.current_allocated_memory()==counts['allocated_bytes.all.current']
            assert pool==torch.accelerator.memory_reserved()==counts['reserved_bytes.all.current']
            assert peak==torch.accelerator.max_memory_allocated()>=live
            assert high==torch.accelerator.max_memory_reserved()>=pool
            assert len(counts)==8
            return [live,pool,peak,high]
        api.empty()
        api.reset()
        baseline=snapshot()
        held=torch.empty(2**20,device='mps')
        allocated=snapshot()
        assert allocated[0]>baseline[0] and allocated[1]>baseline[1]
        del held
        cached=snapshot()
        assert cached[0]==baseline[0] and cached[1]==allocated[1]
        reused=torch.empty(2**20,device='mps')
        assert snapshot()==allocated
        del reused
        api.empty()
        released=snapshot()
        assert released[1]<cached[1] and released[2:]==allocated[2:]
        api.reset()
        reset=snapshot()
        assert reset[:2]==reset[2:]
        memory=[baseline,allocated,cached,released,reset]
        print('queues ready',memory,flush=True)
        x=torch.eye(768,device='mps')
        y=torch.ones_like(x)
        sync=torch.mps.synchronize
        sync()
        setup=perf_counter()-start
        times=[]
        intervals=[]
        pending=0
        both=0
        def work(v):
            for _ in range(10):
                v=v@x
            return v
        for i in range(6):
            row=[None,None]
            for j in (i%2,1-i%2):
                sync()
                t=perf_counter()
                if j==0:
                    expected=work(y+float(i))+work(y*3.)
                    sync()
                else:
                    start,end=api.clock(),api.clock()
                    with api.use(a):
                        start.record()
                        left=work(y+float(i))
                        end.record()
                        api.retain(left,a)
                    pending+=int(not end.query())
                    with api.use(b):
                        right=work(y*3.)
                        right_done=b.record_event()
                        both+=int(not right_done.query() and not end.query())
                        b.wait_event(end)
                        result=left+right
                        done=b.record_event()
                    default.wait_stream(b)
                    copy=result.clone()
                    done.synchronize()
                    default.synchronize()
                    b.synchronize()
                    assert a.query() and b.query()
                    assert done.query() and end.query() and start.query()
                row[j]=1000*(perf_counter()-t)
            ms=start.elapsed_time(end)
            assert ms>0 and ms==start.elapsed_time(end)
            assert copy.is_mps and torch.equal(copy,expected) and torch.equal(copy.cpu(),torch.full((768,768),4.+i))
            intervals.append(ms)
            times.append(row)
            a.collect()
            b.collect()
        print('compute passed',times[-1],flush=True)
        for i in range(10):
            host=torch.arange(262147,dtype=torch.float32)+float(i)
            src=api.pin(host)
            dest=api.pin(torch.empty_like(host))
            assert src.is_pinned() and dest.is_pinned()
            with api.use(a):
                x=api.transfer(src)
                api.retain(x,a)
                ref=weakref.ref(x.untyped_storage())
            with api.use(b):
                b.wait_stream(a)
                dest.copy_(x,non_blocking=True)
                api.retain(x,b)
            del x,src
            assert ref() is not None
            b.synchronize()
            a.synchronize()
            assert torch.equal(dest,host)
            assert ref() is None
        assert not any(q._pending for q in (a,b,default))
        info=dict(device='mps',fallback='0',mode=mode,version=str(torch.__version__),setup=setup,
                  first=times[0],warm=times[1:],median=[median(s) for s in zip(*times[1:])],
                  timing=intervals,pending=pending,both=both,memory=memory,exact=True,copies=10,calls=dict(ctx.counts))
    denied(lambda:end.query())
    denied(lambda:a.synchronize())
    return info


if __name__=='__main__':
    mode=sys.argv[1]
    if mode.startswith('wheel-'):
        assert Path(metalport.__file__).resolve().parent==ROOT/'.cache/round98/unpacked/metalport'
    else:
        assert Path(metalport.__file__).resolve().parent==ROOT/'metalport'
    result=run(mode.split('-')[-1])
    print(result,flush=True)
    (ROOT/f'outputs/round98/streams-{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
