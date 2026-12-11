import math
pi=math.pi
# F107: reimplement model (independent arithmetic) and solve c_flu for STAR phi mean 0.3512
W0=859.;ms=486.;gphi=10.12/2.2  # brief g_omega=10.12; script uses p5 value
def thermo(rs):
    mub=1308/(1+0.273*rs); T=max(135,min(165,165-25*(mub/500)**1.5)); nb=0.08+1.85*(7.7/max(rs,2.4))**0.88; return T,nb
def mean_drho(c,g):
    v=[]
    for rs in [11.5,19.6,27.0,39.0,62.4]:
        T,nb=thermo(rs); e2=c*W0**4*nb**0.72*(150/T)**2; d=4*g*g/(15*ms*ms*T*T)*e2; v.append(min(d,0.08))
    return sum(v)/len(v)
for g in (10.12/2.2,12.2076/2.2):
    c=(0.3512-1/3)/mean_drho(1.0,g)
    print("F107 g_omega=%.4f -> c_flu exact for 0.3512: %.4e ; with 3.20e-5 rho00=%.5f"%(g*2.2,c,1/3+mean_drho(3.2e-5,g)))
for rs in [7.7,200.]:
    T,nb=thermo(rs);print("  sqrt_s",rs,"rho00_phi",1/3+min(4*(12.2076/2.2)**2/(15*ms*ms*T*T)*3.2e-5*W0**4*nb**0.72*(150/T)**2,0.08))
# F108: Landau pole b=24 vs b=20 (complex singlet, V=lam/4 (W^2-W0^2)^2 -> beta=20 lam^2/16pi^2)
lam=1.05;mu0=0.859
for b in (24,20):
    t=16*pi**2*(1/lam-1/(4*pi))/b; print("F108 b=%d LP(lam->4pi)=%.1f GeV; true pole=%.1f GeV"%(b,mu0*math.exp(t),mu0*math.exp(16*pi**2/(b*lam))))
print("F108 sqrt(16pi)*W0=%.3f GeV (SM-like no-Higgs bound with v->W0)"%(math.sqrt(16*pi)*0.859))
print("F108 g_D=m*sqrt(3000):",0.15*math.sqrt(3000),0.35*math.sqrt(3000),"alpha_D(150)=",(0.15*math.sqrt(3000))**2/(4*pi))
# F113
al=1/137.036;me=0.51099895e-3;fa=5.70e-6*1e12/53.00531e-6
print("F113 f_a=%.4e GeV"%fa)
print(" DFSZ g_ae max=%.3e g_ag=%.3e ratio HB=%.0f"%(me/(3*fa),al/(2*pi)*abs(8/3-1.92)/fa,6.6e-11/(al/(2*pi)*abs(8/3-1.92)/fa)))
Cks=3*al**2/(4*pi**2)*1.92*math.log(1/me); Cbad=3*al**2/(4*pi**2)*1.92*math.log(fa)
print(" KSVZ C_ae correct=%.3e (g_ae=%.3e)  script-like=%.3e (g_ae=%.3e) g_ag=%.3e"%(Cks,Cks*me/fa,Cbad,Cbad*me/fa,al/(2*pi)*1.92/fa))
# F110
rho=0.45*(1.97327e-14)**3; th0=math.sqrt(2*rho)/(53.00531e-15*fa); print("F110 theta0=%.3e d_n=%.3e e cm; chi^(1/4)=%.1f MeV"%(th0,2.4e-16*th0,(53.00531e-15*fa)**0.5*1e3))
# F109b
def Gam(m,eps=1e-8):
    s=0
    for ml in (me,0.1056584):
        r=ml/m
        if 2*r<1: s+=al*eps**2*m/3*(1+2*r*r)*math.sqrt(1-4*r*r)
    return s
for m in (0.35,0.15): print("F109b m=%.2f tau=%.3e s ctau=%.2f km"%(m,6.582e-25/Gam(m),2.998e8*6.582e-25/Gam(m)/1e3))
# F114
mn=939.56542;mx=938.5
print("F114 E_g=%.4f MeV Q_ee=%.2f keV anomaly=%.2f sigma BR=%.4f%%"%((mn**2-mx**2)/(2*mn),(mn-mx-2*0.51099895)*1e3,(888.0-877.75)/math.hypot(2.0,0.36),100*(1-877.75/888.0)))
# F111
G=6.674e-11;hb=1.0546e-34;kB=1.380649e-23
for nm,rh in (("diamond",3510.),("Nb",8570.)):
    R=1e-6;m=rh*4/3*pi*R**3;u=1.0;dE=G*m*m/R*(u*u/2-3*u**3/16+u**5/160)
    mHe=6.6465e-27;T=4.;P=1e-12;vb=math.sqrt(8*kB*T/(pi*mHe));Gg=P/(kB*T)*pi*R*R*vb
    w=2*pi*1e5;xz=math.sqrt(hb/(2*m*w));t=1e-6/(xz*w)
    print("F111 %s: m=%.3e kg G_DP=%.2f Hz G_gas(He,4K,1e-14mbar)=%.2f Hz ratio=%.2f; free-expansion time to 1um=%.1f s (fall %.0f m), gas collisions during it=%.0f"%(nm,m,dE/hb,Gg,dE/hb/Gg,t,0.5*9.81*t*t,Gg*t))
    n=rh/1.6605e-27;print("   CSL-GRW (lam=1e-16, rc=1e-7) bulk estimate=%.2e Hz"%(1e-16*n*n*(4/3*pi*R**3)*(4*pi)**1.5*1e-21))
# F117 raw T_kd and Bringmann M_cut
Mpl=1.22e19;hp=1.66*math.sqrt(10.75)/Mpl
for mw in (0.35,0.15):
    ad=(mw*math.sqrt(3000))**2/(4*pi);T=(hp*0.9385*mw**4/(16*pi*al*ad*1e-16))**0.25*1e3
    for Tk in (T,mw*1e3/3):
        g4=10.75**0.25;x=g4*Tk/50
        Mfs=2.9e-6*((1+math.log(x)/19.1)/((0.9385/100)**0.5*x**0.5))**3;Mao=3.4e-6*x**-3
        print("F117 m_WD=%.0f T_kd=%.1f MeV  Bringmann M_fs=%.2e M_ao=%.2e Msun"%(mw*1e3,Tk,Mfs,Mao))
