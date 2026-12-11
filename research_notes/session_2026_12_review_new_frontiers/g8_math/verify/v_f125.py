# Independent 2D tight-binding cavity: quarter stadium + circular hole, with/without 'Hayward' bump, with Peierls flux
import numpy as np, math
from scipy.linalg import eigvalsh
def cav(cx,cy,alpha,pot="none",nx=34,ny=24,hole=0.21):
    xs=np.linspace(0,1.45,nx); ys=np.linspace(0,1,ny); dx=xs[1]-xs[0]
    sites={}; pts=[]
    for i,x in enumerate(xs):
        for j,y in enumerate(ys):
            ins = x<=0.75 or ((x-0.75)/0.7)**2+y**2<=1
            rc=math.hypot(x-cx,y-cy)
            if ins and rc>=hole: sites[(i,j)]=len(pts); pts.append((i,j,rc))
    n=len(pts); H=np.zeros((n,n),complex)
    for a,(i,j,rc) in enumerate(pts):
        if pot=="hayward": v=3.2*0.7*rc*rc/(rc**3+0.7*0.28**2)*dx*dx*18
        elif pot=="gauss": v=2.0*math.exp(-rc**2/0.1)*dx*dx*18
        else: v=0.0
        H[a,a]=4+v
        if (i+1,j) in sites: b=sites[(i+1,j)]; H[a,b]=H[b,a]=-1
        if (i,j+1) in sites: b=sites[(i,j+1)]; t=-np.exp(2j*np.pi*alpha*i); H[a,b]=t; H[b,a]=np.conj(t)
    return eigvalsh(H)
def rr(E):
    s=np.diff(np.sort(E)); s=s[s>1e-10] if False else s; r=np.minimum(s[1:],s[:-1])/np.maximum(s[1:],s[:-1]); r=r[np.isfinite(r)]; return r
rng=np.random.default_rng(7); centers=[(rng.uniform(0.3,0.9),rng.uniform(0.25,0.75)) for _ in range(6)]
for pot in ("none","gauss","hayward"):
    for al in (0.0,0.137):
        r=np.concatenate([rr(cav(cx,cy,al,pot)) for cx,cy in centers])
        print(f"pot={pot:8s} alpha={al}: <r>={r.mean():.4f} +- {r.std()/math.sqrt(len(r)):.4f}  (n={len(r)})")
# no hole, no potential: quarter stadium only
for al in (0.0,0.137):
    r=rr(cav(0.5,0.5,al,"none",hole=0.0)); print(f"quarter-stadium only alpha={al}: <r>={r.mean():.4f}")
print("ref Poisson 0.3863 GOE 0.5307 GUE 0.5996")
