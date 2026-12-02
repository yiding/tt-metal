import json,sys
def load(n): return sorted(json.load(open(f'hw/{n}/client.json'))['requests'],key=lambda r:r['name'])
def cmp(a,b):
    fd=[];ex=0;same=0;tot=0
    for x,y in zip(load(a),load(b)):
        i,j=x['ids'],y['ids']; n=min(len(i),len(j)); d=next((k for k in range(n) if i[k]!=j[k]),n); fd.append(d); ex+=i==j
        same+=d; tot+=max(len(i),len(j))
    print(f"{a} vs {b}: exact {ex}/8, first divergence {fd}, matched prefix {same}/{tot} = {same/tot:.3f}")
for p in sys.argv[1:]: cmp(*p.split(":"))
