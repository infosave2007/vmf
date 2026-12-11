"""Independent adversarial recomputation for g3 (F61-F69). Does NOT import author code."""
import math, numpy as np
c=299792458.; e=1.602176634e-19; me=9.1093837e-31; eps0=8.8541878128e-12; mu0=4e-7*math.pi
h=6.62607015e-34; kB=1.380649e-23; NA=6.02214076e23; u=1.66053907e-27
print("=== F62/F66 synchrotron coefficient from first principles ===")
sT=8*math.pi/3*(e**2/(4*math.pi*eps0*me*c**2))**2
# isotropic nonrel electrons: <P> = 2 sT c U_B <beta_perp^2>, <beta_perp^2>=2kT/(mc^2)
keV=1e3*e
coef=2*sT*c/(2*mu0)*2*keV/(me*c**2)
print("P_syn/(B^2 n_e T_keV) [W m^3 T^-2 keV^-1] =",coef, " (author code uses 6.21e-22)")
print("NRL CGS->SI: 6.21e-28*1e8(G^2)*1e3(eV)*1e-6(n)*1e6(W/m3) =",6.21e-28*1e8*1e3*1e-6*1e6)
def bh(T,fuel):
    if fuel=="DT": BG,mr,C=34.3827,1124656,(1.17302e-9,1.51361e-2,7.51886e-2,4.60643e-3,1.35e-2,-1.0675e-4,1.366e-5)
    else: BG,mr,C=68.7508,1124572,(5.51036e-10,6.41918e-3,-2.02896e-3,-1.9108e-5,1.35776e-4,0,0)
    th=T/(1-T*(C[1]+T*(C[3]+T*C[5]))/(1+T*(C[2]+T*(C[4]+T*C[6]))))
    xi=(BG**2/(4*th))**(1/3)
    return C[0]*th*math.sqrt(xi/(mr*T**3))*math.exp(-3*xi)*1e-6
def ns_pb11(T):  # Nevins-Swain 2000 fit (from memory), cm^3/s -> m^3/s; valid 50-500 keV
    BG,mr=22589.,859526.; C=(4.4467e-14,-5.9357e-2,2.0165e-1,1.0404e-3,2.7621e-3,-9.1653e-6,9.8305e-7)
    th=T/(1-T*(C[1]+T*(C[3]+T*C[5]))/(1+T*(C[2]+T*(C[4]+T*C[6]))))
    xi=(BG**2/(4*th))**(1/3)
    sv=C[0]*th*math.sqrt(xi/(mr*T**3))*math.exp(-3*xi)
    sv+=5.41e-15*T**-1.5*math.exp(-148/T)
    return sv*1e-6
for T in (50,100,200,300,350): print(f"pB11 NS-fit(memory) T={T}: {ns_pb11(T):.3e} m3/s")
print("DHe3 BH 100 keV:",bh(100,'DHe3'), " DT 65 keV:",bh(65,'DT'))
def brem(ne,Te,zeff):
    t=Te/511.; return 5.34e-37*ne**2*math.sqrt(Te)*(zeff*(1+0.7936*t+1.874*t*t)+2.54*t+0.56*t*t)
def dhe3(Ti,r,B,pol,phi=0.03,ne=2e20,boost=1.5):
    Te=r*Ti; n1=n2=ne/3; sv=bh(Ti,'DHe3')*(boost if pol else 1)
    Pf=n1*n2*sv*18.35*1e3*keV; Pb=brem(ne,Te,5/3); Ps=phi*coef*B*B*ne*Te*(1+2.5*Te/511)
    return Pf,Pb,Ps
for pol in (True,False):
    best=max(((Ti,)+dhe3(Ti,1,10,pol) for Ti in np.linspace(15,190,176)),key=lambda x:x[1]/(x[2]+x[3]))
    Ti,Pf,Pb,Ps=best; print(f"DHe3 pol={pol} B=10T Te=Ti phi=0.03 best over T: Ti={Ti:.0f} Pf={Pf/1e6:.2f} Pb={Pb/1e6:.2f} Ps={Ps/1e6:.2f} Q={Pf/(Pb+Ps):.3f}")
Pf,Pb,Ps=dhe3(105,1,10,True); print(f" at 105 keV: Pf={Pf/1e6:.2f} Pb={Pb/1e6:.3f} Ps={Ps/1e6:.2f} Q={Pf/(Pb+Ps):.3f}")
# transparency needed for Q_rad+syn = 1 and =3 at 105 keV, 10 T
for Qt in (1,3,5):
    phi=(Pf/Qt-Pb)/(coef*100*2e20*105*(1+2.5*105/511)); print(f"  phi needed for Q={Qt}: {phi:.4f}")
# lower B (FRC-like beta) check: B=5T
for B in (3,5,7):
    best=max(((Ti,)+dhe3(Ti,1,B,True) for Ti in np.linspace(15,190,176)),key=lambda x:x[1]/(x[2]+x[3]))
    print(f"  B={B}T pol best Q_rad+syn={best[1]/(best[2]+best[3]):.2f} at Ti={best[0]:.0f}  (P_fus fixed n, so not a beta-limited comparison)")
print("=== F66 part C (75 keV, Te/Ti 0.85, 12 T) ===")
for boost in (1.5,1.213):
    Pf,Pb,Ps=dhe3(75,0.85,12,True,boost=boost); print(f" boost={boost}: Pf={Pf/1e6:.2f} Pb={Pb/1e6:.3f} Ps(corr)={Ps/1e6:.2f} rad_frac={(Pb+Ps)/Pf:.3f}; with 1e-5 coef rad_frac={(Pb+Ps*1e-5)/Pf:.3f}")
PD_PHe=0.427; print(" polarisation boost 1+0.5*P_D*P_He =",1+0.5*PD_PHe)
T_inv=36.8*12.32/math.log(2); print(" steady T inventory for 36.8 kg/yr decay:",T_inv,"kg")
print("=== F64 ===")
tau=2.1969811e-6; Xc=132.7; lc=1/((1/Xc-0.0045)*tau); print(" implied lambda_c =",lc," Q_th(5GeV)=",Xc*17.59/5000)
k=0.96; nu=2.5; print(" fissions per neutron k/(nu(1-k)) =",k/(nu*(1-k)))
print(" Th229m MJ/kg =",8.356*e/(229*u)/1e6, " Pu238 W/kg=",5.593e6*e/(238*u)*math.log(2)/(87.7*3.15576e7))
print(" muCF neutrons per 5 GeV muon =",Xc," vs spallation ~25-30 n/GeV*5 =",125,"-",150)
print("=== F65 ===")
nps=2.5e9/(17.59e6*e); nyr=nps*3.15576e7*0.85
for f in (0.1,0.25,0.4):
    kg=f*nyr/NA*196.9666/1e3
    lam=math.log(2)/(186.1*86400); A0=5e-4*NA/196.9666*lam; tcl=186.1/365.25*math.log2(A0)
    net=(90000-5000)*math.exp(-0.07*min(tcl,15)); dl=kg*net/(2.5e3*0.4*8766*0.85)
    print(f" f={f}: Au {kg:.0f} kg/yr, A0={A0:.3e} Bq/g, t_clear={tcl:.2f} yr, LCOE drop {dl:.2f} $/MWh")
print(" Mo-99 mass check: ~1e4 6-day Ci/week *~4.5 EOB factor / 4.8e5 Ci/g *52 =",1e4*4.5/4.8e5*52,"g/yr")
print("=== F67 ===")
g=9.80665; print(" geodesy 1e-19 c^2/g [mm]=",1e-19*c*c/g*1e3, " nav 1e-17*100d*c [cm]=",1e-17*100*86400*c*100)
E=8.35574*e; print(" lambda nm=",h*c/E*1e9," kJ/kg=",1e25*E/3180/1e3, " ratio Li-ion",0.9e6/(1e25*E/3180))
print(" full-inversion emitted power per cm^3 (tau 630 s):",1e19*E/630,"W ; Rayleigh (193/148.38)^2=",(193/148.38)**2)
print(" gamma Th229 MHz/T=",0.36*7.6226/2.5," supp=",(28025/(0.36*7.6226/2.5))**2, " n^3 for tau 630->2510:",2510/630)
print("=== F68 (own roofline) ===")
def bytes_(bpw,kvb,L,B=16): return 70e9*bpw/8+B*L*80*2*8*128*kvb/8
for L in (4096,32768,131072):
    fp8=bytes_(8,8,L); nvg=bytes_(4.426,4,L)*1.06; int4=bytes_(4.25,4,L)*1.06; int4b=bytes_(4.25,4,L)
    print(f" L={L}: save NVG={1-nvg/fp8:.3f}, generic INT4 g128(+6% ovh)={1-int4/fp8:.3f}, INT4 no ovh={1-int4b/fp8:.3f}; J/token independent of N_GPU (TDP*bytes/(BW*B))")
print("=== F69 ===")
f=53e-6*e/h; gam=1.76085963e11; print(" f GHz=",f/1e9," B0 T=",2*math.pi*f/gam)
fa=1.07e11; print(" m_a(QCD) at fa=1.07e11:",5.691e-6*1e12/fa*1e6,"ueV; fa from m_nu=0.05eV via (alpha_s/4pi)^2 v^2/fa with alpha_s=0.118:",(0.118/4/math.pi)**2*246**2/0.05*1e-9*1e9/1e9,"GeV")
gD=0.51099895e-3/(3*fa); print(" g_aee DFSZ(cos^2b=1)=",gD)
hbarc=1.97326980e-16
def ba(g,rho=0.4): r=rho*1e6*hbarc**3; return g/math.sqrt(4*math.pi/137.036)*2.2e5/c*math.sqrt(r)/1.9535e-16
b=ba(gD); print(" b_a DFSZ [T] =",b,"(script convention; Barbieri-amplitude convention is /sqrt2)")
def P(V,dH,Ms=0.245,g=gD,f=f,rho=0.4):
    w=2*math.pi*f; tm=2/(gam*dH*1e-4); ta=1e6/w; te=1/(1/tm+1/ta)
    return 0.25/3*w*gam*Ms/mu0*V*te*ba(g,rho)**2
Ppoly=P(1e-3,20); Psc=P(10e-6,0.5); print(f" P poly 1L={Ppoly:.3e} W, SC 10cm3={Psc:.3e}, per-cm3 SC/poly={P(1e-6,0.5)/P(1e-6,20):.1f}, ratio volumes-driven={Ppoly/Psc:.2f}")
Eph=h*f
def gmin(rdc,eta,t=100*3600,Pd=Ppoly):
    s2=25; r=(s2+math.sqrt(s2*s2+4*s2*rdc*t))/(2*t); return gD*math.sqrt(r/eta*Eph/Pd)
for rdc,eta in ((1e-4,0.7),(1e-2,0.7),(1,0.5),(85,0.43)): print(f" SPD dark={rdc} eta={eta}: g_min(1L poly,100h)={gmin(rdc,eta):.3e}")
for V,lab in ((80e-6,'80 cm3 (script)'),(10*4/3*math.pi*(1.05e-3)**3,'10x2.1mm spheres (QUAX 2020)')):
    print(f" QUAX-like P at g=1.7e-11, 10.7GHz, V={lab} [{V*1e6:.4f} cm3]: {P(V,1.0,g=1.7e-11,f=10.7e9,rho=0.45):.3e} W")
print(" lambda in YIG (eps~15) at 12.8 GHz [mm]=",c/f/math.sqrt(15)*1e3," vs 1 L cube side 100 mm")
