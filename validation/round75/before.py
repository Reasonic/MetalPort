from extract import ROOT,DEST,OUT,extract
BASE=ROOT/'.cache/round75'
OPS=('paged_attention_v2',)
from pathlib import Path
import sys
import json
import metalport

if __name__=='__main__':
    mode=sys.argv[1]
    digest=extract()
    sys.path.insert(0,str(DEST))
    if mode=='before':
        assert Path(metalport.__file__).resolve().parent==BASE/'before/metalport'
        scope=metalport.enable('cpu',root=DEST,placement='source')
    else:
        from validation.round41.segment import competitor
        from contextlib import nullcontext
        competitor(mode)
        scope=nullcontext()
    absent=[]
    with scope:
        import partition75
        import torch
        query=torch.ones(1,1,32)
        key=torch.zeros(1,1,8,8,4)
        value=torch.zeros(1,1,32,8)
        slots=torch.tensor([0],dtype=torch.int64)
        flash=torch.zeros(1,8,1,32)
        unit=torch.tensor(1.)
        args={'paged_attention_v2':(torch.empty_like(query),torch.empty(1,1,1),torch.empty(1,1,1),
                                    torch.empty(1,1,1,32),query,key,value,1,1.,torch.zeros(1,1,dtype=torch.int32),
                                    torch.ones(1,dtype=torch.int32),8,1,None,'auto',unit,unit),
              'reshape_and_cache':(query,query.clone(),key,value,slots,'auto',unit,unit),
              'reshape_and_cache_flash':(query,query.clone(),flash,flash.clone(),slots,'auto',unit,unit)}
        for name in OPS:
            try:
                getattr(partition75,name)(*args[name])
            except AttributeError as exc:
                assert name in str(exc)
                absent.append(name)
    assert tuple(absent)==OPS
    (OUT/(mode+'.json')).write_text(json.dumps(dict(absent=absent,sha256=digest),indent=2)+'\n')
