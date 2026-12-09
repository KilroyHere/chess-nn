import json,struct,sys
import numpy as np
p=sys.argv[1]; f=open(p,'rb'); n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n)); base=8+n
def get(k):
    v=h[k]; a,b=v['data_offsets']; f.seek(base+a); raw=np.frombuffer(f.read(b-a),dtype=np.uint16)
    return (raw.astype(np.uint32)<<16).view(np.float32).reshape(v['shape'])
W=get('templates.weight'); B=get('templates.bias')
T=np.concatenate([W.T, B[None]],0).reshape(17,64,64)   # rows=query sq, cols=key sq
r=np.arange(64)//8; c=np.arange(64)%8
dr=r[None,:]-r[:,None]; dc=c[None,:]-c[:,None]
rel={
 'self':(dr==0)&(dc==0),
 'rank/file':((dr==0)^(dc==0)),
 'diagonal':(np.abs(dr)==np.abs(dc))&(dr!=0),
 'knight':((np.abs(dr)==1)&(np.abs(dc)==2))|((np.abs(dr)==2)&(np.abs(dc)==1)),
 'king-adj':(np.maximum(np.abs(dr),np.abs(dc))==1),
 'pawn-fwd-diag':(dr==1)&(np.abs(dc)==1),
 'pawn-back-diag':(dr==-1)&(np.abs(dc)==1),
}
X=np.stack([np.ones(4096)]+[m.ravel().astype(float) for m in rel.values()],1)
# richer: add distance one-hot (chebyshev 1..7) and direction-specific rays
cheb=np.maximum(np.abs(dr),np.abs(dc))
X2=np.concatenate([X]+[((cheb==d)).ravel()[:,None].astype(float) for d in range(1,8)]+
   [((np.sign(dr)==sr)&(np.sign(dc)==sc)&((dr==0)|(dc==0)|(np.abs(dr)==np.abs(dc)))).ravel()[:,None].astype(float) for sr in(-1,0,1) for sc in(-1,0,1) if (sr,sc)!=(0,0)],1)
def r2(X,y):
    beta,*_=np.linalg.lstsq(X,y,rcond=None); res=y-X@beta; return 1-res.var()/y.var()
print("density of chess-geometry graph (queen lines + knight), excl self:", ((rel['rank/file']|rel['diagonal']|rel['knight']).sum())/ (64*63))
print(f"{'tmpl':>5} {'std':>6} " + " ".join(f"{k[:10]:>10}" for k in rel) + "   R2geom R2geom+dist/dir")
for i,t in enumerate(T):
    y=t.ravel(); s=y.std(); z=(y-y.mean())/s
    means=[z[m.ravel()].mean() for m in rel.values()]
    name='bias' if i==16 else str(i)
    print(f"{name:>5} {s:6.3f} "+" ".join(f"{m:10.2f}" for m in means)+f"   {r2(X,y):.2f}   {r2(X2,y):.2f}")
