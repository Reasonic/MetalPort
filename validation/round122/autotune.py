import sys
import json
import torch
from metalport.compiler import use_compiler
import metalport
from cuda122 import HERE,OUT


def main():
    sys.path.insert(0,str(HERE))
    rows=[]
    with use_compiler(triton_command=sys.argv[1:]),metalport.enable('mps',root=HERE) as active:
        import tune122
        for n in (97,100019):
            for shift in (1.,2.):
                x=torch.linspace(-10,10,n)+shift
                actual=tune122.run(x.to('mps'))
                ref=torch.where(x>0,x*.125,-x)
                assert torch.equal(actual.cpu(),ref)
            scores=list(tune122.transform.timings.values())[-1]
            best=list(tune122.transform.cache.values())[-1]
            assert len(scores)==3 and best==min(scores)[1]
            rows.append(dict(n=n,times=scores,best=best))
        assert active.counts['compiler/tuning_trial']==6 and active.counts['compiler/tuning_hit']==2
        print(rows)
        (OUT/'autotune.json').write_text(json.dumps(dict(rows=rows,counts=active.counts),indent=2)+'\n')


if __name__=='__main__':
    main()
