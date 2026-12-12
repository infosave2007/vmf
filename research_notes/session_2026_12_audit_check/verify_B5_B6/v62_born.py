"""Verifier 6.2: own dense detailed-balance generator (written from f126:63-94 formula) + own propagation by
symmetrised eigen-decomposition (not the repo's implicit stepping). Targets: Born |psi|^2 and non-Born ones."""
import json, numpy as np
n=41; x=np.linspace(-4,4,n); dx=x[1]-x[0]; X,Y=np.meshgrid(x,x,indexing="ij")
sp=np.exp(-((X-1.1)**2+Y**2)/(2*1.15**2)+1j*2.6*X); sm=np.exp(-((X+1.1)**2+Y**2)/(2*1.15**2)-1j*2.6*X)
psi=(sp+sm)*((X-0.15)+1j*(Y-0.15)+0.25)
rho0=np.exp(-((X-1.4)**2+(Y+1.2)**2)/(2*0.85**2))+1e-6; rho0/=rho0.sum()*dx*dx
def norm(p): p=p+1e-6*p.max(); return p/(p.sum()*dx*dx)
rng=np.random.default_rng(7)
targets={"born_abs_psi_2":np.abs(psi)**2,"abs_psi_1":np.abs(psi),"abs_psi_4":np.abs(psi)**4,
 "uniform":np.ones_like(X),"random_lognormal":np.exp(rng.normal(size=X.shape)),
 "wrong_state_single_slit":np.abs(sp)**2}
def relax(peq,T):
    p=peq.ravel(); N=p.size; idx=np.arange(N).reshape(n,n)
    # symmetric form S = P^-1/2 G P^1/2 ; G_ab = w/pb, w = sqrt(pa pb)/dx^2  => S_ab = 1/dx^2 (edges), S_aa = -sum_b sqrt(pb/pa)/dx^2
    S=np.zeros((N,N))
    for (a,b) in list(zip(idx[:-1,:].ravel(),idx[1:,:].ravel()))+list(zip(idx[:,:-1].ravel(),idx[:,1:].ravel())):
        S[a,b]=S[b,a]=1/dx**2; S[a,a]-=np.sqrt(p[b]/p[a])/dx**2; S[b,b]-=np.sqrt(p[a]/p[b])/dx**2
    w,V=np.linalg.eigh(S)
    y=V@(np.exp(w*T)*(V.T@(rho0.ravel()/np.sqrt(p))))
    r=y*np.sqrt(p)
    G_peq_resid=float(np.max(np.abs((V*w)@(V.T@np.sqrt(p))))) # S sqrt(p) = 0
    return r, float(np.sort(w)[-2]), float(w.max()), G_peq_resid
out={}
born=norm(np.abs(psi)**2).ravel()
for k,t in targets.items():
    peq=norm(t); row={}
    for T in (15.0,120.0):
        r,gap,top,res=relax(peq,T)
        row[f"corr_with_target_T{int(T)}"]=float(np.corrcoef(r,peq.ravel())[0,1])
        row[f"corr_with_born_T{int(T)}"]=float(np.corrcoef(r,born)[0,1])
        row[f"L1_to_target_T{int(T)}"]=float(np.sum(np.abs(r-peq.ravel()))*dx*dx)
    row["spectral_gap"]=-gap; row["top_eig"]=top; row["stationarity_resid"]=res
    out[k]=row; print(k,{a:round(b,5) for a,b in row.items()})
json.dump(out,open("v62_born.json","w"),indent=1)
