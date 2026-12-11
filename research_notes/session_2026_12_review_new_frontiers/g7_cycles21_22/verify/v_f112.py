# Independent Kerr-Hayward check: horizons, ISCO, 3:2 epicyclic radii (sympy exact derivatives)
import sympy as sp, numpy as np, math
from scipy.optimize import brentq
r,th,a,l=sp.symbols('r th a l',positive=True)
m=r**3/(r**3+2*l**2)
Sig=r**2+a**2*sp.cos(th)**2
D=r**2-2*m*r+a**2
gtt=-(1-2*m*r/Sig); gtp=-2*m*r*a*sp.sin(th)**2/Sig
gpp=(r**2+a**2+2*m*r*a**2*sp.sin(th)**2/Sig)*sp.sin(th)**2
grr=Sig/D; gthth=Sig
E,L=sp.symbols('E L')
det=gtt*gpp-gtp**2
V=(gpp/det)*E**2-2*(-gtp/det)*E*L+(gtt/det)*L**2+1
f=lambda ex: sp.lambdify((r,a,l),ex.subs(th,sp.pi/2),'mpmath')
import mpmath as mp; mp.mp.dps=30
G=[f(x) for x in (gtt,gtp,gpp,grr,gthth)]
dG=[f(sp.diff(x,r)) for x in (gtt,gtp,gpp)]
Vrr=sp.lambdify((r,a,l,E,L),sp.diff(V,r,2).subs(th,sp.pi/2),'mpmath')
Vtt=sp.lambdify((r,a,l,E,L),sp.diff(V,th,2).subs(th,sp.pi/2),'mpmath')
Df=sp.lambdify((r,a,l),D,'mpmath')
def orb(rv,av,lv):
    tt,tp,pp,rr,hh=[g(rv,av,lv) for g in G]; dtt,dtp,dpp=[g(rv,av,lv) for g in dG]
    disc=dtp**2-dtt*dpp
    if disc<=0: return None
    Om=(-dtp+mp.sqrt(disc))/dpp
    n2=-(tt+2*tp*Om+pp*Om**2)
    if mp.im(n2)!=0 or n2<=0: return None
    ut=1/mp.sqrt(n2); En=-(tt+tp*Om)*ut; Ln=(tp+pp*Om)*ut
    wr2=Vrr(rv,av,lv,En,Ln)/(2*rr*ut**2); wt2=Vtt(rv,av,lv,En,Ln)/(2*hh*ut**2)
    return float(Om),float(wr2),float(wt2)
HZ=2.99792458e8/(2*math.pi*1476.625038)
ELL=2.2016728785467903
def kerr_isco(a_):
    z1=1+(1-a_*a_)**(1/3)*((1+a_)**(1/3)+(1-a_)**(1/3)); z2=math.sqrt(3*a_*a_+z1*z1)
    return 3+z2-math.sqrt((3-z1)*(3+z1+2*z2))
for name,M,av in [("CygX1",21.2,0.98),("GRS1915",12.4,0.98),("XTEJ1550",9.1,0.5),("GROJ1655",5.4,0.7),("Rem4.8",4.8,0.88)]:
    lv=ELL/(1.476625038*M)
    rs=np.linspace(0.3,3,3000); Dmin=min(float(Df(x,av,lv)) for x in rs)
    # a_max for horizon: Delta min=0
    amax=brentq(lambda aa: min(float(Df(x,aa,lv)) for x in np.linspace(0.3,2.5,1500)),0.5,0.99999)
    for lab,ll in (("Kerr",0.0),("NVG",lv)):
        grid=np.linspace(0.6,12,1200); vals=[]
        for x in grid:
            o=orb(x,av,ll); vals.append(None if o is None else o)
        # ISCO: outermost r where wr2 changes sign from + (outside) to - (inside)
        isco=None
        for i in range(len(grid)-1,0,-1):
            o1,o0=vals[i],vals[i-1]
            if o1 and o0 and o1[1]>0 and o0[1]<=0:
                isco=brentq(lambda x: orb(x,av,ll)[1],grid[i-1],grid[i]); break
        # all 3:2 roots
        roots=[]
        for i in range(len(grid)-1):
            o0,o1=vals[i],vals[i+1]
            if o0 and o1 and o0[1]>0 and o1[1]>0 and o0[2]>0 and o1[2]>0:
                g0=math.sqrt(o0[2]/o0[1])-1.5; g1=math.sqrt(o1[2]/o1[1])-1.5
                if g0*g1<0:
                    rr_=brentq(lambda x:(lambda o: math.sqrt(o[2]/o[1])-1.5)(orb(x,av,ll)),grid[i],grid[i+1])
                    o=orb(rr_,av,ll); roots.append((round(rr_,4),round(HZ/M*math.sqrt(o[2]),2)))
        inner=min((x for x,o in zip(grid,vals) if o),default=None)
        stable_in=[x for x,o in zip(grid,vals) if o and o[1]>0]
        print(name,lab,"innermost circ orbit r=",inner,"innermost stable r=",round(min(stable_in),3) if stable_in else None,"l/M=%.4f"%ll,"Dmin=%.4f"%(Dmin if ll else av*av-1),"a_max(horizon)=%.4f"%amax,"ISCO=",None if isco is None else round(isco,4),"kerrBPT=%.4f"%kerr_isco(av),"3:2 roots (r, nu_theta Hz)=",roots)
