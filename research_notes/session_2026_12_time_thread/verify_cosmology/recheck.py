import math, numpy as np
from scipy.optimize import minimize_scalar
from scipy.integrate import quad
c=299792458.; G=6.67430e-11; hbar=1.054571817e-34; kB=1.380649e-23; MeV=1.602176634e-13
hbarc=197.3269804e-15; Msun=1.98847e30
rho_MeV4=1.05*859.0**4/4; print("rho_c MeV^4",rho_MeV4)
rho_J=rho_MeV4/hbarc**3*MeV; rho_kg=rho_J/c**2
Tmax=lambda r,g:(30*r/(math.pi**2*g))**0.25
for g in (61.75,52.5,47.5,40): print("g",g,"Tmax",Tmax(rho_MeV4,g))
# lattice-ish: HotQCD e/T^4 ~ 12.5 at 300 MeV -> g_QCD=12.5*30/pi^2
gl=12.5*30/math.pi**2+2+7/8*(8+6); print("lattice-ish g*",gl,"Tmax",Tmax(rho_MeV4,gl))
Hmax=math.sqrt(2*math.pi*G*rho_kg/3); print("Hmax",Hmax, "1/Hmax s",1/Hmax, "c/Hmax km",c/Hmax/1e3)
T0=2.7255*kB/MeV
def f_today(x,g=61.75,gs0=3.909):
    rho=x*rho_MeV4; H=math.sqrt(8*math.pi*G*x*rho_kg*(1-x)/3); T=Tmax(rho,g)
    return H/(2*math.pi)*(gs0/g)**(1/3)*T0/T
print("f(x=1/2)",f_today(0.5),"f(x=1/3)",f_today(1/3))
r=minimize_scalar(lambda x:-f_today(x),bounds=(1e-3,0.999),method='bounded'); print("argmax x",r.x,f_today(r.x))
# standard formula check (GR H at T): 1.65e-5 Hz *(f/H)*(T/100GeV)*(g/100)^(1/6)
T=Tmax(rho_MeV4/2,61.75); print("std GR f*sqrt(1-x)",1.65e-5/(2*math.pi)*(T/1e5)*(61.75/100)**(1/6)*math.sqrt(0.5))
print("f scaling with g: g=50 ->",f_today(1/3,50))
# C6: e-folds
H0=67.4e3/3.0857e22; MH=c**3/(2*G*H0); mcrit=3*math.sqrt(3)/4*c**2*math.sqrt(3*c**4/(8*math.pi*G*rho_J))/G
ell=math.sqrt(3*c**4/(8*math.pi*G*rho_J)); print("ell km",ell/1e3,"MH",MH,"Mcrit/Msun",mcrit/Msun)
print("script N",math.log(MH/mcrit)/3)
# horizon problem: comoving Hubble radius today vs at end of inflation at rho_c (instant reheating at T(rho_c))
Trh=Tmax(rho_MeV4,61.75); a_ratio=(3.909/61.75)**(1/3)*T0/Trh
H_inf=math.sqrt(8*math.pi*G*rho_kg/3)  # de Sitter at rho_c
N_h=math.log(a_ratio*H_inf/H0); print("a_rh/a0",a_ratio,"N horizon (inflation at rho_c)",N_h)
R_rh=a_ratio*c/H0; print("today's Hubble radius at reheat (m)",R_rh,"N from ell",math.log(R_rh/ell))
E_rh=rho_kg*4/3*math.pi*R_rh**3; print("mass-energy of that patch at reheat kg",E_rh,"/MH",E_rh/MH)
# C4 Tolman
s_th=2.03e89+1.93e89; s_bh=3.1e104+5.9e97; gr=(s_th+s_bh)/s_th
print("growth",gr,"laps from S=1",math.log(s_th)/math.log(gr))
# entropy of one Hubble patch at bounce
Tf=Trh/197.3269804; s=2*math.pi**2/45*61.75*Tf**3*1e45  # per m^3
S_patch=s*4/3*math.pi*ell**3; print("S one Hubble patch at bounce",S_patch)
print("laps from one patch, no export",math.log(s_th/S_patch)/math.log(gr))
for d in (3.08e-9,1e-3,5e-3): print("export delta",d,"laps from 1:",math.log(s_th)/math.log1p(d),"from patch:",math.log(s_th/S_patch)/math.log1p(d))
# CMB photon entropy in particle-horizon volume (46.3 Gly comoving)
Tm=2.7255*kB/(hbar*c); s_g=4*math.pi**2/45*Tm**3; V=4/3*math.pi*(46.3e9*9.4607e15)**3
print("S_CMB particle horizon",s_g*V,"s_gamma per cm3",s_g*1e-6)
# EBL entropy estimate (CIB ~25 nW/m2/sr, COB ~25)
def dil_entropy(I,Tcol):
    u=4*math.pi*I/c; aT4=4*5.670374e-8/c*Tcol**4; eps=u/aT4
    # integrate entropy of diluted Planck spectrum
    k=kB; 
    def integrand(x):
        n=eps/math.expm1(x); return x*x*((1+n)*math.log1p(n)-n*math.log(n))
    def numint(x): n=eps/math.expm1(x); return x*x*n
    Sint=quad(integrand,1e-6,60,limit=200)[0]; Nint=quad(numint,1e-6,60,limit=200)[0]
    pref=(kB*Tcol/(hbar*c))**3/math.pi**2
    return pref*Sint, pref*Nint, eps
for name,I,Tc in (("CIB",25e-9,24.0),("COB",25e-9,4500.0)):
    S_,N_,e=dil_entropy(I,Tc); print(name,"s per m3",S_,"n per cm3",N_*1e-6,"S/photon",S_/N_,"eps",e,"ratio to CMB+nu s",S_/(s_g*(1+1.93/2.03)))
# speed-of-time quantities
print("thermal-time rate kT/hbar at Tmax",Trh*MeV/hbar,"today",2.7255*kB/hbar,"ratio",Trh/T0)
