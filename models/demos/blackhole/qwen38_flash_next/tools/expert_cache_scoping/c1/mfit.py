import json,glob,sys,numpy as np,collections
d=sys.argv[1]; R=int(sys.argv[2]); cached=set(map(int,sys.argv[3].split(",")))
recs=[json.loads(l) for f in glob.glob(d+"/prof/mlog-*.jsonl") for l in open(f)]
by=collections.defaultdict(list)
for L,r,D,M,us in recs:
    if r==R: by[L].append((D,M,us))
X=[];Y=[]
for L,v in by.items():
    a=np.array(v)
    if L in cached: continue
    X.append(a[:,1].mean()); Y.append(a[:,2].mean())
b,a=np.polyfit(X,Y,1); print(f"R{R} uncached layers per-layer means: a {a:.1f} us, b {b:.2f} us/expert ({len(X)} layers)")
# per-call fit
A=np.array([x for L,v in by.items() if L not in cached and L!=min(by) for x in v])
b2,a2=np.polyfit(A[:,1],A[:,2],1); print(f"  per-call fit (excl first layer): a {a2:.1f} b {b2:.2f}")
for L in sorted(cached|{min(by)}):
    v=np.array(by[L]); print(f"  L{L}: D {v[:,0].mean():.1f} M {v[:,1].mean():.1f} hit {1-v[:,1].sum()/v[:,0].sum():.3f} allhit {(v[:,1]==0).mean():.3f} us {v[:,2].mean():.0f} model {a2+b2*v[:,1].mean():.0f}")
