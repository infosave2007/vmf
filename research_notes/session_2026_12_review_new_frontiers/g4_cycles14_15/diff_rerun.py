import json,sys
a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2]))
def flat(d,p=""):
    out={}
    if isinstance(d,dict):
        for k,v in d.items(): out.update(flat(v,p+"/"+k))
    elif isinstance(d,list):
        for i,v in enumerate(d): out.update(flat(v,p+f"[{i}]"))
    else: out[p]=d
    return out
fa,fb=flat(a),flat(b)
def same(x,y):
    if isinstance(x,float) and isinstance(y,float): return abs(x-y)<=1e-9*max(abs(x),1e-300)
    return x==y
diff=[k for k in set(fa)|set(fb) if not same(fa.get(k),fb.get(k))]
print("  diffs:",len(diff),sorted(diff)[:6]); print("  gates:",b.get("gates",{}).get("all_gates_passed"), b.get("status"))
