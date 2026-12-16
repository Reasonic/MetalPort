"""Verify ordering and live memory against the real MPS APIs."""
from pathlib import Path
import json
import os
import sys
from time import perf_counter
import importlib.util
import torch
import metalport

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round38'


def run(mode):
    old=mode=='before'
    assert Path(metalport.__file__).resolve().parent==(ROOT/'.cache/round38/before' if old else ROOT)/'metalport'
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    report=dict(mode=mode,device='mps',fallback='0',torch=torch.__version__,
        mps_devices=torch.mps.device_count(),cuda_available=torch.cuda.is_available(),
        mps_features={k:hasattr(torch.mps,k) for k in ('Event','Stream','Graph','current_allocated_memory',
            'max_memory_allocated','driver_allocated_memory','recommended_max_memory')},
        imports={k:importlib.util.find_spec(k) is not None for k in ('onnx','onnxruntime','tensorrt')})
    with metalport.enable('mps',root=HERE,placement='source' if old else mode) as active:
        import backend
        sync=torch.mps.synchronize
        sync()
        if old:
            for name,fn in [('event',backend.make_event),('stream',backend.streams)]:
                try:
                    fn()
                except (RuntimeError,AssertionError) as exc:
                    report[name]=str(exc).splitlines()[0][:100]
            x=torch.ones(1024,1024,device='mps')
            sync()
            report.update(native_bytes=torch.mps.current_allocated_memory(),redirected_bytes=backend.memory())
            return report
        stream,default=backend.streams()
        assert stream is default
        before=backend.memory()
        assert before==torch.mps.current_allocated_memory()
        x=torch.randn(1024,1024,generator=torch.Generator().manual_seed(108)).to('mps')
        sync()
        after=backend.memory('cuda:0')
        assert after==torch.mps.current_allocated_memory() and after-before>=x.numel()*x.element_size()
        report.update(before=before,after=after,driver_bytes=torch.mps.driver_allocated_memory())
        reference=x@x.T
        sync()
        results=[]
        start,end=backend.make_event(),backend.make_event()
        for _ in range(5):
            t=perf_counter()
            start.record()
            for j in range(8):
                a=x@x.T
            ready=stream.record_event()
            stream.wait_event(ready)
            out=a+1
            del a
            end.record(stream)
            pending=end.query()
            end.synchronize()
            ms=(perf_counter()-t)*1000
            assert end.query() and ready.query()
            assert start.query()
            torch.testing.assert_close(out,reference+1)
            results.append(dict(wall_ms=ms,immediate_query=pending))
            del out
        del x,reference
        sync()
        report.update(results=results,released=backend.memory(),calls=dict(active.counts))
        assert report['released']<after
    return report


if __name__=='__main__':
    import faulthandler
    faulthandler.dump_traceback_later(30,exit=True)
    mode=sys.argv[1]
    report=run(mode)
    print(report)
    (OUT/(mode+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
