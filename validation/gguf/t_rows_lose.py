import json,sys,re
from collections import defaultdict
# LOG MODE CTX rows... : per group calls, traced ms, estimate without the timestamp price, atlas rule
f,mode,ctx=sys.argv[1:4]; W=[int(x) for x in sys.argv[4:]]
R={'iq4_xs':417,'q5_K':458,'q6_K':486,'q8_0':545,'bf16':600}
B={'iq4_xs':4.5,'q4_K':4.5,'q5_K':5.5,'q6_K':6.5625,'q8_0':8.5,'bf16':16,'f16':16}
D={1:8,2:14.0,3:19.2,4:23.8,6:31.5,8:38.2,9:41.4,12:49.7,16:59.3}
for l in open(f):
    if not l.startswith('DATA '): continue
    d=json.loads(l[5:])
    if d['mode']!=mode: continue
    from statistics import median
    for w in W:
        G=defaultdict(lambda:[0,0.,0.]); 
        for k,(n,us) in d['ops'][f'c{ctx}w{w}t'].items():
            node,op,dims,ker=k.split('|'); s=dims.split('/'); o=op.split('+')[0]; src=s[1] if len(s)>1 else ''
            ty,_,sh=src.partition(':'); rule=0
            if o=='MUL_MAT_ID' or o=='SWIGLU': g='experts'
            elif '8192x260' in src or 'more_mix' in ker or 'short_mix' in ker or 'few_mix' in ker: g='dense Q8_0 8192x260 + its SiLU'
            elif o=='FLASH_ATTN_EXT': g='attention'
            elif o=='LIGHTNING_INDEXER' or o=='TOP_K' : g='sparse index (indexer, top-k)'
            elif o=='MUL_MAT' and ty in R:
                a,b=[int(x) for x in sh.split('x')[:2]]; by=a*b*B[ty]/8
                g='head Q6_K 2048x248320' if b==248320 else f'dense {ty} {a}x{b}' if by>1e6 and ty!='bf16' else 'dense, small weights under 1 MB and bf16'
                rule=max(by/R[ty]/1e3+5, by/600e3)*n if b!=248320 else by/600e3
                if 'mul_mat' : pass
            elif o in('GATED_DELTA_NET','SSM_CONV') or 'window' in ker: g='delta net + window'
            else: g='small 32-bit work'
            G[g][0]+=n; G[g][1]+=us/1e3; G[g][2]+=rule/1e3
        N=sum(x[0] for x in G.values()); T=sum(x[1] for x in G.values()); U=median(x[0] for x in d['gpu'][f'c{ctx}w{w}u']); wall=median(d['wall'][f'c{ctx}w{w}u'])
        c=(T-U)/N
        G['experts'][2]=40*(10.7+3.83*D[w])/1e3 if w in D else 0
        print(f"== {mode} rows {w}: untraced GPU {U:.2f} wall {wall:.2f}, traced {T:.2f}, {N:.0f} ops, price of a timestamp {c*1e3:.2f} us per op; expert bytes at 600 GB/s {40*1.70*D.get(w,0)/600:.2f} ms")
        for g,(n,t,r) in sorted(G.items(),key=lambda x:-x[1][1]): print(f"| {g} | {n:.0f} | {t:.2f} | {max(0,t-c*n):.2f} | {r:.2f} |")
