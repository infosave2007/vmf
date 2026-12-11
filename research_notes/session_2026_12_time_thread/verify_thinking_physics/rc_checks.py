import numpy as np, math
from scipy.linalg import expm
RNG=np.random.default_rng(20261211)
N=30; TH=0.1; OM=2.0; DE=0.5; KT,KV,KS,W=3000,1000,1500,200
def gen(o,g,d):
    g2=g/2; return np.array([[-g2,d,0,0],[-d,-g2,-o,0],[0,o,-g,-g],[0,0,0,0]])
def run(u,g,mask):
    s=np.array([0,0,-1.,1]); F=np.empty((len(u),len(mask))); S=np.empty((len(u),3)); c={}
    for k,uk in enumerate(u):
        for i,mi in enumerate(mask):
            o=OM*(0.2+mi*uk); key=round(o,12)
            if key not in c: c[key]=expm(gen(o,g,DE)*TH)
            s=c[key]@s; F[k,i]=0.5*(1+s[2])
        S[k]=s[:3]
    return F,S
def score(f,t,binary=False):
    a,b,cc=W,W+KT,W+KT+KV; best=None
    X=lambda x: np.hstack([x,np.ones((len(x),1))])
    for lam in 10.0**np.arange(-9,2):
        w=np.linalg.solve(X(f[a:b]).T@X(f[a:b])+lam*np.eye(f.shape[1]+1),X(f[a:b]).T@t[a:b])
        e=np.mean((X(f[b:cc])@w-t[b:cc])**2)
        if best is None or e<best[0]: best=(e,lam)
    w=np.linalg.solve(X(f[a:cc]).T@X(f[a:cc])+best[1]*np.eye(f.shape[1]+1),X(f[a:cc]).T@t[a:cc])
    p=X(f[cc:])@w; tt=t[cc:]
    if binary: return float(np.mean((p>.5)==(tt>.5)))
    return float(max(0,1-np.mean((p-tt)**2)/np.var(tt)))
n=W+KT+KV+KS
bits=RNG.integers(0,2,n); u=RNG.uniform(0,.5,n)
mask=RNG.choice([-1.,1.],N)*RNG.uniform(.5,1,N)
print("Omega range /Gamma:", OM*(0.2+mask.min()*0.5), OM*(0.2+mask.max()*0.5))
F,S=run(u,1.0,mask)
def delayed(x,d): return np.r_[np.zeros(d),x[:-d]]
# recall vs additive readout noise
for sig in (0,1e-6,1e-4,1e-3,1e-2):
    Fn=F+np.random.default_rng(1).normal(0,sig,F.shape)
    print("sigma",sig,"recall r2 d=1..3",[round(score(Fn,delayed(u,d)),3) for d in (1,2,3)])
# Dambre: memory passes through 3-dim Bloch vector at end of step k-1 -> state S[k-1]
# Check linear MC using only S[k-1] (3 numbers) + u_k features
Fs=np.column_stack([delayed(S[:,0],1),delayed(S[:,1],1),delayed(S[:,2],1)])
print("linear recall from 3-dim carried state, d=1..3",[round(score(Fs,delayed(u,d)),3) for d in (1,2,3)])
# quadratic baseline: degree-2 polynomial of (u_k, u_{k-1}) for XOR and NARMA2
b=0.5*bits
def quad(x):
    a0,a1,a2=x,delayed(x,1),delayed(x,2)
    return np.column_stack([a0,a1,a2,a0*a1,a1*a2,a0*a2,a0**2,a1**2,a2**2,a0**3,a1*a1*a2])
xor=np.r_[0,np.logical_xor(bits[1:],bits[:-1]).astype(float)]
print("quadratic window XOR acc", score(quad(b),xor,True))
y=np.zeros(n)
for k in range(2,n): y[k]=0.4*y[k-1]+0.4*y[k-1]*y[k-2]+0.6*u[k]**3+0.1
print("NARMA2 std", y[W:].std(), "poly window r2", score(quad(u),y))
print("NARMA2 mean-only baseline var share: linear in u_k only r2", score(u[:,None],y), "u_k^3 only", score((u**3)[:,None],y))
