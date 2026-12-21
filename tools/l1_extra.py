"""Extra numbers for A2: readers of the layer-1 heads (summary of l1core_n9.json) and how much of each layer-1
head's write is a function of (square, piece). PYTHONPATH=. python tools/l1_extra.py"""
import json, torch, numpy as np
torch.set_num_threads(4)
from tools.hooked import Hooked, Val, splits
d=json.load(open('experiments/interp/l1core_n9.json'))
print(json.dumps(d['probes_after_layer1'],indent=0))
for h in d['composition']:
    rows=d['composition'][h]
    att=[r for r in rows if r['head']!='mlp']
    rnd=np.mean([r[k+'_random'] for r in att for k in 'qkv'])
    for k in 'qkv':
        t=sorted(att,key=lambda r:-r[k])[:5]; print(h,k,'random mean %.3f'%rnd,[(f"L{r['layer']}.{r['head']}",round(r[k],3)) for r in t])
    m=[r for r in rows if r['head']=='mlp']; print(h,'mlp in', [(r['layer'],round(r['in'],3),round(r['in_random'],3)) for r in m][:6])
    ch=sorted(d['attention_change'][h],key=lambda r:-r['attention_tv'])[:8]; print(h,'attn change',[(f"L{r['layer']}.{r['head']}",round(r['attention_tv'],3)) for r in ch])
    allv=[r['attention_tv'] for r in d['attention_change'][h]]; print(h,'median attn TV', np.median(allv))
# piece dependence of every layer-1 head's write
hk=Hooked('weights/n9_full_ema'); val=Val(); dev=splits(len(val))['dev'][:2000]
H,HD=hk.H,hk.HD
S=torch.zeros(H,64,13,hk.D,dtype=torch.float64); S2=torch.zeros(H,dtype=torch.float64); C=torch.zeros(64,13,dtype=torch.float64); n=0
tot=torch.zeros(H,hk.D,dtype=torch.float64)
with torch.no_grad():
    for i in range(0,len(dev),200):
        b,a=val.tensors(dev[i:i+200]); o=hk.run(b,a,keep=('heads',))
        oh=torch.nn.functional.one_hot(b,13).double()
        for h in range(H):
            w=hk.head_write(0,h,o.heads[0][:,h]).double()  # B,64,D
            S[h]+=torch.einsum('bsd,bsc->scd',w,oh); S2[h]+=(w**2).sum(); tot[h]+=w.sum((0,1))
        C+=oh.sum(0); n+=len(b)*64
for h in range(H):
    mu=tot[h]/n; m=S[h]/C[:,:,None].clamp_min(1)
    between=float((C[:,:,None]*(m-mu)**2).sum()/n); total=float(S2[h]/n-(mu**2).sum())
    # piece-only part (ignoring square): occupied squares
    print(f"L1.{h+1}: share of write variance explained by (square, piece) {between/total:.3f}; write RMS {np.sqrt(S2[h].item()/n):.0f}; piece-dependent RMS {np.sqrt(between):.0f}")
