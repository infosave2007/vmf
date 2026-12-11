import math, numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
GM=1.476625038; C=299792.458
print("=== F122 independent forward map")
def df(M,a,ell,wall="author"):
    mk=GM*M; lm=ell/mk
    D=lambda r: r*r-2*r**4/(r**3+2*lm**2)+a*a
    rph=2*(1+math.cos(2/3*math.acos(-a)))
    if wall=="author":
        rg=np.linspace(0.25,2,200); rw=rg[np.argmin(D(rg))]
    elif wall=="cont":
        rw=minimize_scalar(D,bounds=(0.25,2),method='bounded').x
    elif wall=="center": rw=1e-6
    if min(D(np.linspace(1e-3,3,4000)))<=0: return 0.0, None
    I=quad(lambda r:(r*r+a*a)/D(r),rw,rph,limit=200)[0]
    return 1/(2*I*mk/C), rw
M,a,ell=4.80,0.88,2.2016728785467903
for w in ("author","cont","center"):
    v,rw=df(M,a,ell,w); print(f"wall={w:7s} r_wall={rw:.4f}M  Delta_f={v:.2f} Hz")
mk=GM*M; lm=ell/mk; D=lambda r: r*r-2*r**4/(r**3+2*lm**2)+a*a
print("ell/M=",lm," min Delta=",min(D(np.linspace(0.01,3,30000))), " Kerr a=0.88 r_+=",1+math.sqrt(1-a*a))
# ergoregion: g_tt=0 where r^2-2m(r)r+a^2 cos^2 = 0 -> in equatorial plane r^2-2m r <0 ?
r=np.linspace(0.01,3,30000); print("equatorial ergoregion exists (r^2-2 m r<0 somewhere):", np.any(r*r-2*r**4/(r**3+2*lm**2)<0))
v0,_=df(M,a,ell); 
for da in (0.01,-0.01): print(f"a{da:+}: dln f/da-> {(df(M,a+da,ell)[0]-v0)/v0*100:+.2f}%")
for dm in (0.01,-0.01): print(f"M{dm:+.0%}: Delta_f change {(df(M*(1+dm),a,ell)[0]-v0)/v0*100:+.2f}%")
# critical ell for horizon disappearance at a=0.88
ec=brentq(lambda e: min(r*r-2*r**4/(r**3+2*(e/mk)**2)+a*a)-1e-12,0.5,2.2); print("ell at which horizon disappears (M=4.8,a=.88):",round(ec,4),"km")
print("=== F127 independent Kerr epicyclic 3:2")
HZ=C/(2*math.pi*GM)  # c^3/(2 pi G Msun) in Hz
def freqs(r,a):
    Op=1/(r**1.5+a); nr2=Op**2*(1-6/r+8*a/r**1.5-3*a*a/r**2); nt2=Op**2*(1-4*a/r**1.5+3*a*a/r**2); return Op,nr2,nt2
def r32(a):
    f=lambda r: math.sqrt(freqs(r,a)[2])/math.sqrt(max(freqs(r,a)[1],1e-30))-1.5
    rs=np.linspace(30,1.3,3000); prev=f(rs[0])
    for x0,x1 in zip(rs[:-1],rs[1:]):
        if freqs(x1,a)[1]<=0: break
        v=f(x1)
        if prev*v<=0: return brentq(f,x1,x0)
        prev=v
def nu_u(M,a): r=r32(a); return HZ/M*math.sqrt(freqs(r,a)[2])
src=[("GRO J1655-40",450,5.4,0.3,0.70),("XTE J1550-564",276,9.1,0.6,0.49),("GRS 1915+105",168,12.4,1.9,0.98)]
for n,nu,Mm,sM,ai in src:
    afit=brentq(lambda x: nu_u(Mm,x)-nu,0.0,0.99)
    print(f"{n}: Kerr a_fit={afit:.4f}; nu_u(a_ind={ai})={nu_u(Mm,ai):.1f} Hz -> z={(nu_u(Mm,ai)-nu)/3:+.1f} (sig 3Hz); sigma_nu from mass={nu*sM/Mm:.1f} Hz; z incl mass err={(nu_u(Mm,ai)-nu)/math.hypot(3,nu*sM/Mm):+.1f}")
