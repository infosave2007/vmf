"""Reviewer check F121: is K(r) really maximal at r=0 (cap 24/ell^4)?"""
import sympy as sp, numpy as np
r,M,l=sp.symbols('r M ell',positive=True)
f=1-2*M*r**2/(r**3+2*M*l**2); fp=sp.diff(f,r); fpp=sp.diff(fp,r)
K=fpp**2+4*fp**2/r**2+4*(1-f)**2/r**4
Kf=sp.lambdify((r,M,l),K,'numpy')
for Mv in (0.5,1,5,100):
    rr=np.linspace(1e-4,10*max(Mv,1),200001); kk=Kf(rr,Mv,0.8)
    i=np.argmax(kk); print(f"M={Mv}: K(0)=24/l^4={24/0.8**4:.3f}  max K={kk[i]:.3f} at r={rr[i]:.4f}  ratio={kk[i]/(24/0.8**4):.3f}")
# horizon check
for Mv in (1,5):
    rr=np.linspace(1e-4,50,400001); fv=1-2*Mv*rr**2/(rr**3+2*Mv*0.64); print("M",Mv,"min f",fv.min(), "horizon" if fv.min()<0 else "horizonless")
