"""Independent adversarial recomputation for g9 (F129-F134). Does not import author code."""
import math, csv, json
import numpy as np
from scipy.optimize import brentq, minimize_scalar
hbarc=197.3269804; W0=859.0; lam=1.05
print("=== ell from rho_c ===")
rho=lam/4*W0**4; Mpl=1.220890e22; G=1/Mpl**2
ellinv=math.sqrt(8*math.pi/3*G*rho); ell_km=hbarc/ellinv*1e-18
print("rho_c MeV^4",rho,"ell km",ell_km,"Mcrit Msun",3*math.sqrt(3)/4*ell_km/1.476625038)
print("rho_c MeV/fm^3",rho/hbarc**3)
# ---------------- F129
print("=== F129 ===")
N=4096; x=np.linspace(-20,20,N,endpoint=False); dx=x[1]-x[0]
def an(psi):
    p=np.abs(psi)**2; p/=p.sum()*dx
    mx=(x*p).sum()*dx; vx=((x-mx)**2*p).sum()*dx
    k=2*np.pi*np.fft.fftfreq(N,dx); ph=np.fft.fft(psi); q=np.abs(ph)**2; dk=abs(k[1]-k[0]); q/=q.sum()*dk
    mk=(k*q).sum()*dk; vk=((k-mk)**2*q).sum()*dk
    Sx=-(p[p>0]*np.log(p[p>0])).sum()*dx; Sk=-(q[q>0]*np.log(q[q>0])).sum()*dk
    dpdx=np.gradient(p,dx); I=(dpdx[p>1e-300]**2/p[p>1e-300]).sum()*dx
    return math.sqrt(vx*vk), Sx+Sk, vx*I
g=an(np.exp(-x**2/4)); print("gauss dxdp,BBM,CR",g,"1+ln pi",1+math.log(math.pi))
c=an(np.exp(-(x-2.5)**2/(4*.36))+np.exp(-(x+2.5)**2/(4*.36))); print("cat",c,"BBM excess",c[1]-1-math.log(math.pi))
s=an(np.exp(-(x-1.5)**2/1.2+2.5j*x)+np.exp(-(x+1.5)**2/1.2-2.5j*x)); print("slit",s)
print("dx_min fm",hbarc/W0,"tau_QSL(W0) s",math.pi*6.582119569e-25/(2*0.859))
# ---------------- F130
print("=== F130 DP ===")
Gs=6.674e-11; hb=1.054571817e-34
def EG(m,R,d):
    l=d/(2*R)
    if l>=1: return Gs*m*m*(6/(5*R)-1/d)
    return Gs*m*m/R*(2*l**2-1.5*l**3+0.2*l**5)
m=8570*4/3*math.pi*1e-18
print("Nb m",m,"Gamma_DP exact",EG(m,1e-6,1e-6)/hb)
mA=92.906*1.66054e-27; Nat=m/mA
for R0 in (4e-10,1e-14):
    print(" granular term R0=",R0,"Gamma",Nat*1.2*Gs*mA**2/R0/hb)
print("Yb ion Gamma",EG(2.84e-25,1e-14,1e-6)/hb, "transmon",EG(1e-19,1e-6,1e-9)/hb)
# ---------------- F131
print("=== F131 ===")
Tt=np.array([100,120,140,156.5,175,200,250,300,350,450.]); et=np.array([.139,.1252,.1154,.1116,.1165,.1258,.1457,.1648,.1824,.2139])
def chan(rs,kap=0.75,expo=0.29,T0=None):
    T0=90*rs**expo if T0 is None else T0
    te=0.6*(T0/min(140,T0))**3; tau=np.linspace(0.6,max(0.65,te),2000)
    T=T0*(0.6/tau)**(1/3); e=np.interp(T,Tt,et); chi=1/(1+np.exp(-(T-156.5)/5))
    gam=kap*T/hbarc/(4*math.pi*e)*chi; V=math.exp(-np.trapz(gam,tau))
    return T0,2*math.sqrt(2)*V,max(0,(3*V-1)/2)
for rs in (7.7,200,5020): print(rs,chan(rs))
# realistic T0: Bjorken eps ~ dNch/deta^... use T0 ~ (dN/dy)^(1/3); dNch/deta(0-5%): 7.7:~300? 200:~690, 5020:~1940
for rs,T0 in ((7.7,190),(200,330),(5020,470)): print("realistic-ish T0",rs,chan(rs,T0=T0))
print("Lambda c tau 7.89e13 fm in-fireball frac", 1-math.exp(-10/7.89e13))
# ---------------- F132
print("=== F132 ===")
GMs=1.476625038
def dmin(a,lm):
    f=lambda r: r*r-2*r*r**3/(r**3+2*lm*lm)+a*a
    res=minimize_scalar(f,bounds=(1e-4,3),method='bounded',options={'xatol':1e-12}); return res.fun
def mthr(a):
    return brentq(lambda M: dmin(a,ell_km/(GMs*M)),1.0,40)
for a in (0,0.5,0.6,0.68,0.7,0.8,0.88,0.95): print("a",a,"M_thr",round(mthr(a),4))
def athr(M):
    lm=ell_km/(GMs*M)
    if dmin(0,lm)>0: return 0.0
    return brentq(lambda a: dmin(a,lm),0,1.2)
rows={}
with open('/home/user/vmf/verification/data/gwtc_events.csv') as fh:
    for r in csv.DictReader(fh):
        n=(r['commonName'] or r['id']).strip(); v=int(float(r['version'] or 0))
        def F(k):
            try: return float(r[k])
            except: return None
        mf=F('final_mass_source'); imp=False
        if mf is None:
            if F('total_mass_source') is not None: mf=0.95*F('total_mass_source'); imp=True
            elif F('mass_1_source') is not None and F('mass_2_source') is not None: mf=0.95*(F('mass_1_source')+F('mass_2_source')); imp=True
        if mf is None or F('luminosity_distance') is None: continue
        if n not in rows or v>=rows[n]['v']: rows[n]=dict(v=v,mf=mf,imp=imp,dl=F('luminosity_distance'),q=(F('mass_2_source') or 0)/(F('mass_1_source') or 1),chi=F('chi_eff'))
print("unique",len(rows),"imputed among unique",sum(r['imp'] for r in rows.values()),"heavy>10",sum(r['mf']>10 for r in rows.values()))
print("lightest heavy Mf",min(r['mf'] for r in rows.values() if r['mf']>10))
for n,r in sorted(rows.items(),key=lambda t:t[1]['mf'])[:6]:
    q=r['q']; eta=q/(1+q)**2
    print(n,round(r['mf'],3),"imp",r['imp'],"a_thr",round(athr(r['mf']),3),"chi_f(nonspin fit)",round(2*math.sqrt(3)*eta-3.871*eta**2+4.028*eta**3,3))
# SNR prefactor: author 4G/(5 pi c^3 D^2) vs Flanagan-Hughes 2G/(5 pi^2 c^3 D^2)
print("SNR^2 ratio author/FH",(4/(5*math.pi))/(2/(5*math.pi**2)),"SNR ratio",math.sqrt(2*math.pi))
# own echo-SNR implementation with FH prefactor
Gsi=6.6743e-11; csi=299792458.0; Msun=1.98892e30; Mpc=3.0856775814913673e22
f=np.linspace(20,5000,9961)
def asdET(f): return 3.5e-25*np.sqrt((8/f)**8+(70/f)**1.8+0.5+(f/850)**1.8)
def dEdf(M,R=0.5):
    df=1966.705*4.8/M; fc=2400*4.8/M; bw=1100*4.8/M; env=np.exp(-0.5*((f-fc)/bw)**2)
    gc=max(22,df*(1-R)/(math.pi*math.sqrt(R))); comb=sum(1/(1+((f-n*df)/gc)**2) for n in range(1,5))
    raw=env*comb; return 0.004*R*R*M*Msun*csi**2*raw/np.trapz(raw,f)
def snr(M,D,pref):
    return math.sqrt(pref(D)*np.trapz(dEdf(M)/(f*f*asdET(f)**2),f))
pa=lambda D:4*Gsi/(5*math.pi*csi**3*(D*Mpc)**2); pf=lambda D:2*Gsi/(5*math.pi**2*csi**3*(D*Mpc)**2)
for M,D,lab in ((4.8,40,'4.8@40'),(2.8,40,'GW170817'),(3.23,150,'GW190425'),(4.826,203,'GW230529')):
    sa=snr(M,D,pa); sf=snr(M,D,pf); print(lab,"author-pref SNR",round(sa,2),"FH SNR",round(sf,2),"FH horizon SNR8 Mpc",round(D*sf/8,1))
print("ET ASD model at 1k,2k,4k Hz",asdET(np.array([1000.,2000.,4000.])))
# ---------------- F133
print("=== F133 ===")
def hor(M):
    mc=3*math.sqrt(3)/4
    if M<=mc*(1+1e-12): return math.sqrt(3),0.0
    rp=brentq(lambda r:r**3-2*M*r*r+2*M,math.sqrt(3),2*M+1)
    return rp, M*rp*(rp**3-4*M)/(2*math.pi*(rp**3+2*M)**2)
res=minimize_scalar(lambda M:-hor(M)[1],bounds=(1.31,3),method='bounded',options={'xatol':1e-10})
print("Tmax",-res.fun,"at M/ell",res.x)
TK=(-res.fun)*hbarc/(ell_km*1e18)*1e6/8.617333e-5; print("Tmax K",TK)
print("ell/l_Planck",ell_km*1e3/1.616255e-35,"(ell/lP)^2",(ell_km*1e3/1.616255e-35)**2)
def page(dt=0.02,n=1000,stride=1,sig=3e5,off=0.5):
    M=3.5; S=0; sc=math.pi*3; pk=0; tp=None
    for k in range(n+1):
        rp,T=hor(M); avail=max(0,math.pi*rp*rp-sc)+off; sp=min(S,avail)
        if tp is None and S>=avail: tp=k*dt
        if k%stride==0 or k==n: pk=max(pk,sp)
        if k<n:
            dm=min(sig*4*math.pi*rp*rp*T**4*dt,max(0,M-3*math.sqrt(3)/4))
            if dm>0 and T>1e-12: S+=4/3*dm/T
            M=max(3*math.sqrt(3)/4,M-dm)
    return pk,sp,S,tp,M
print("stride25",page(stride=25)); print("stride1",page()); print("dt=0.002",page(dt=0.002,n=10000))
# first law check T dS/dM with S=pi r+^2
for M in (1.35,2,4):
    h=1e-6; dS=(math.pi*hor(M+h)[0]**2-math.pi*hor(M-h)[0]**2)/(2*h); print("T dS/dM",M,hor(M)[1]*dS)
# ---------------- F134 analytic SFF slopes over [0.22,0.85]
print("=== F134 ===")
t=np.linspace(0.22,0.85,200)
Kgue=np.minimum(t,1); Kgoe=2*t-t*np.log(1+2*t)
print("analytic slope GUE",np.polyfit(t,Kgue,1)[0],"GOE",np.polyfit(t,Kgoe,1)[0])
