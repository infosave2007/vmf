"""Verifier 6.3/6.4. (6.3) own numeric Hessian (finite differences, no sympy) of V over a grid: sign of min eigenvalue.
(6.4) rotor transfer matrix in the FOURIER (Bessel) basis, not on a theta grid: K = D C D,
C_nn = 2 pi e^{-beta} I_n(beta), D_mn = e^{-c} I_{m-n}(c), c = a_m0^2/2."""
import json, math, numpy as np
from scipy.special import ive
out={}
W0=859.0; lam=1.05; q=782.6/859.0
def V(v):
    W,A1,A2,A3=v; return lam/4*(W*W-W0*W0)**2+0.5*q*q*W*W*(A1*A1+A2*A2+A3*A3)
def hess_min(v,h=1e-2):
    v=np.array(v,float); H=np.zeros((4,4))
    for i in range(4):
        for j in range(4):
            ei=np.eye(4)[i]*h; ej=np.eye(4)[j]*h
            H[i,j]=(V(v+ei+ej)-V(v+ei-ej)-V(v-ei+ej)+V(v-ei-ej))/(4*h*h)
    return float(np.linalg.eigvalsh(H).min())
pts={"vacuum":(W0,0,0,0),"W=0":(1e-9,0,0,0),"W=0.5W0":(0.5*W0,0,0,0),"W=W0,A1=2W0":(W0,2*W0,0,0),"W=W0,A1=W0":(W0,W0,0,0),"W=W0,A1=700":(W0,700,0,0),"W=W0,A1=800":(W0,800,0,0)}
out["hessian_min_eig_MeV2"]={k:hess_min(v,h=1.0) for k,v in pts.items()}
# analytic threshold at W=W0: det of (W,A1) block = 2 lam W0^2 * q^2 W0^2 - (2 q^2 W0 A1)^2 - (q^2 A1^2)(q^2 W0^2) -> solve
# block: [[lam(3W^2-W0^2)+q^2 A^2, 2 q^2 W A],[2 q^2 W A, q^2 W^2]] ; det = q^2W^2(2 lam W0^2 + q^2A^2) - 4 q^4 W^2 A^2 = q^2 W0^2 (2 lam W0^2 - 3 q^2 A^2)
out["A_threshold_at_W0_MeV"]=math.sqrt(2*lam*W0*W0/(3*q*q))
out["gap_input_qW0"]=q*W0
# fraction of random points (W in (0,1.5W0), |A|<1.5W0) with negative min eigenvalue
rng=np.random.default_rng(3); neg=0; N=4000
for _ in range(N):
    v=[rng.uniform(1,1.5*W0)]+list(rng.uniform(-1.5*W0,1.5*W0,3))
    Wv,A=v[0],np.array(v[1:]); 
    H=np.zeros((4,4)); H[0,0]=lam*(3*Wv*Wv-W0*W0)+q*q*A@A; H[0,1:]=H[1:,0]=2*q*q*Wv*A; H[1:,1:]=np.eye(3)*q*q*Wv*Wv
    neg+= np.linalg.eigvalsh(H).min()<0
out["fraction_nonconvex_random_box"]=neg/N
def gap(beta,am0,nmax=60):
    n=np.arange(-nmax,nmax+1); c=0.5*am0*am0
    C=np.diag(2*math.pi*ive(np.abs(n),beta))               # e^{-beta} I_n(beta)
    D=ive(np.abs(n[:,None]-n[None,:]),c) if c>0 else np.eye(len(n))  # e^{-c} I_{m-n}(c)
    K=D@C@D
    w=np.sort(np.linalg.eigvalsh(0.5*(K+K.T)))[::-1]
    return float(-math.log(w[1]/w[0]))
out["gap_beta20_am0.5"]=gap(20,0.5); out["gap_beta4_am0.5"]=gap(4,0.5)
out["massless_beta100"]=gap(100,0.0); out["massless_beta20"]=gap(20,0.0)
m=0.7826; rows=[]
for a in (0.5,0.25,0.125,0.0625,0.015625,0.00390625):
    b=1/(0.1*a); nm=max(60,int(6*math.sqrt(b))+20)
    g=gap(b,m*a,nm); g0=gap(b,0.0,nm)
    rows.append(dict(a=a,beta=b,m_from_gap_GeV=g/a,massless_control_GeV=g0/a,excess_GeV=(g-g0)/a,harmonic_estimate_GeV=m*math.sqrt(a/10)))
out["continuum_rows"]=rows
json.dump(out,open("v63_64_f119.json","w"),indent=1); print(json.dumps(out,indent=1))
