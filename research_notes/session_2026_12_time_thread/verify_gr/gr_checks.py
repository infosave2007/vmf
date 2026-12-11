import math, numpy as np, sympy as sp
C=299792458.0;G=6.67430e-11;HBAR=1.054571817e-34;KB=1.380649e-23;MSUN=1.98847e30;MEV=1.602176634e-13;HC=197.3269804e-15
LP=math.sqrt(HBAR*G/C**3)
rho_mev4=1.05*859.0**4/4; rho=rho_mev4/HC**3*MEV
ell=math.sqrt(3*C**4/(8*math.pi*G*rho)); Mell=C**2*ell/G
print("ell km",ell/1e3,"Mell",Mell/MSUN)
# Hayward extremal, symbolic
r,m,l=sp.symbols('r m l',positive=True)
f=1-2*m*r**2/(r**3+2*m*l**2)
sol=sp.solve([sp.numer(sp.together(f)),sp.diff(sp.numer(sp.together(f)),r)],[r,m],dict=True)
print("extremal",sol)
# core density: f ~ 1 - r^2/l^2
print("core series", sp.series(f,r,0,4))
# bounce Hubble
x=sp.symbols('x',positive=True); Gs,rc=sp.symbols('G rho_c',positive=True)
H2=sp.Rational(8,3)*sp.pi*Gs*x*rc*(1-x)
xm=sp.solve(sp.diff(H2,x),x)[0]; print("x at Hmax",xm, "Hmax^2",sp.simplify(H2.subs(x,xm)))
Hmax=math.sqrt(2*math.pi*G*rho/(3*C**2)); print("c/Hmax / ell",C/Hmax/ell)
# horizon radius vs r_s window
mm=lambda rr: rr**3/(2*(rr**2-1))  # in units ell, geometric mass
print("M(r+=2ell)/Mell",mm(2.0),"Msun",mm(2.0)*Mell/MSUN,"Mcrit Msun",3*math.sqrt(3)/4*Mell/MSUN)
print("r+ extremal/ell",math.sqrt(3))
for rr in (math.sqrt(3),2.0,3.0):
    mbar=3/(8*math.pi*(rr**2-1)); print("mean density inside r+ / rho_c at r+=",rr, mbar/(3/(8*math.pi)))
# river
for lab,M in (("Mcrit",3*math.sqrt(3)/4*Mell),("10",10*MSUN),("SgrA",4.3e6*MSUN),("M87",6.5e9*MSUN)):
    rs=2*G*M/C**2; rr=np.geomspace(1e-4*ell,1e3*rs,200001); v=np.sqrt(rs*rr**2/(rr**3+rs*ell**2))
    i=v.argmax(); print(lab,"vmax",v[i],"analytic",(2*rs/ell)**(1/3)/math.sqrt(3),"rpeak km",rr[i]/1e3)
    # trapped region extent where v>1
    tr=rr[v>1]; print("   trapped r- r+ km", (tr.min()/1e3, tr.max()/1e3) if len(tr) else None)
# GW frequency
T0=2.7255*KB/MEV; g=61.75
Tst=(30*rho_mev4/2/(math.pi**2*g))**0.25
a=(3.909/g)**(1/3)*T0/Tst
print("T*",Tst,"f(H/2pi)",Hmax/(2*math.pi)*a,"f(H)",Hmax*a)
# Kamionkowski standard formula f=1.65e-5 Hz (T/100GeV)(g/100)^(1/6) for f*=H*_std
print("kamionkowski f*=H_std:",1.65e-5*(Tst/1e5)*(g/100)**(1/6))
# e-folds: mass and horizon
mh=9.24e52; Mc=3*math.sqrt(3)/4*Mell; print("Nmass",math.log(mh/Mc)/3)
H0=67.4e3/3.0857e22; print("Hubble mass c^3/(2GH0)",C**3/(2*G*H0))
# horizon problem: need a_end H_end >= a0 H0 (instant reheating at rho_c, Hinf=sqrt(8piG rho_c/3) de Sitter)
Hinf=math.sqrt(8*math.pi*G*rho/(3*C**2)); Treh=(30*rho_mev4/(math.pi**2*g))**0.25
ar=(3.909/g)**(1/3)*T0/Treh
print("N_horizon (instant reheat, rho_c)",math.log(Hinf*ar/H0))
# throat vs F47
rs=2*G*2*Mell/C**2; print("script r*/ell for M=2 Mell",(rs*ell**2)**(1/3)/ell,"F47 Rmin/ell 1.123")
# throat vs BH entropy
for lab,M in (("Mcrit",Mc),("10",10*MSUN),("SgrA",4.3e6*MSUN)):
    rs=2*G*M/C**2; rst=(rs*ell**2)**(1/3); print(lab,"throat/S_BH",(rst/rs)**2)
