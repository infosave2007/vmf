"""Independent recomputations for F70-F79 (verifier, no author functions imported)."""
import math, numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, fsolve
hbar=1.054571817e-34; G=6.674e-11; kB=1.380649e-23; amu=1.66053907e-27; mu0=4e-7*math.pi
print("== F70"); Mpl_red=2.435e18; W0=0.859
print("xi=(Mpl_red/W0)^2 =",(Mpl_red/W0)**2, " full Mpl:",(1.2209e19/W0)**2)
print("== F71 Kittel in-plane: B(B+mu0Ms)=B0^2")
for f in [12.82e9]:
    B0=f/(28.025e9); print(" sphere B0=",B0)
    for mMs in [0.245,0.49*0+0.37]:
        print("  mu0Ms",mMs," B=",(-mMs+math.sqrt(mMs**2+4*B0**2))/2)
lam0=3e8/12.82e9; print(" lambda_eff(eps=15)=",lam0/math.sqrt(15)*1e3,"mm; sinc^2:",np.sinc(1.5/(lam0/math.sqrt(15)*1e3))**2)
print(" axion de Broglie lambda (m_a c^2=h f, v=1e-3c):",lam0/1e-3,"m")

print("== F72A separable gaussian 1S0")
hb2M=41.471  # hbar^2/M MeV fm^2
def kcot(k,Gc,a):
    # T(k)=g^2/(-1/G - J(k)); J principal value: -(1/hb2M)/(2pi^2)*P int q^2 g(q)^2/(q^2-k^2)*2 dq ... do numerically
    f=lambda q: (q*q*math.exp(-2*a*a*q*q)-k*k*math.exp(-2*a*a*k*k))/(q*q-k*k) if abs(q-k)>1e-9 else 0.0
    I1,_=quad(f,0,30/a,limit=400,points=[k])
    # PV int_0^inf k^2 g(k)^2/(q^2-k^2) of constant part: PV int dq/(q^2-k^2)=0
    J=-(1.0/hb2M)*(2/(2*math.pi**2))*I1
    # on-shell: tan delta = -pi*(k/2)(M) ... use f=-(M/4pi)T, k cot d = -1/f + ik -> real part
    T=math.exp(-2*a*a*k*k)/(-1.0/Gc - J)
    f_amp=-(1/(4*math.pi*hb2M))*T*hb2M*hb2M/hb2M  # M/(4pi) with M=1/hb2M
    f_amp=-(1.0/(4*math.pi*hb2M))*T
    return -1.0/f_amp
Gc,a=989.998,0.84255
ks=np.array([1e-3,0.02,0.04])
vals=[kcot(k,Gc,a) for k in ks]
asc=-1/vals[0]; r0=2*(vals[2]-vals[0])/(ks[2]**2-ks[0]**2)
print(" a_s=",asc," r0~",r0)
def gap(kF,Gc=Gc,a=a):
    eF=hb2M/2*kF**2
    def eq(D):
        f=lambda q: q*q*math.exp(-2*a*a*q*q)/math.sqrt((hb2M/2*q*q-eF)**2+(D*math.exp(-a*a*q*q))**2)
        I,_=quad(f,0,12/a,limit=400,points=[kF])
        return 1-Gc/(2*math.pi**2)*I/2
    try: return brentq(eq,1e-6,30)
    except ValueError: return 0.0
for kF in [0.4,0.6,0.8,0.9,1.0,1.2,1.4]:
    D=gap(kF); print("  kF",kF," Delta(k=kF)=",D*math.exp(-a*a*kF*kF))

print("== F73 static Hayward shadow, l=beta*M")
for beta in [0.1,0.2,0.3,0.4,0.5,0.6]:
    f=lambda r: 1-2*r*r/(r**3+2*beta**2)
    g=lambda r: f(r)/r**2
    rp=brentq(lambda r:(g(r+1e-6)-g(r-1e-6)),2.2,3.5)
    b=rp/math.sqrt(f(rp)); print("  beta",beta," dD/D=",b/(3*math.sqrt(3))-1)
Msun_km=1.4766
for name,M in [("M87",6.5e9),("SgrA",4.3e6),("2.5Msun",2.5),("5Msun",5)]: print(" ",name,"l/M=",2.2017/(M*Msun_km))

print("== F74 DP / gas")
def EG(m,R,dx):
    u=dx/R
    return G*m*m/R*((u*u/2-3*u**3/16+u**5/160) if u<2 else 6/5-1/u)
def gas(P,T,R,mg=4):
    n=P*100/(kB*T); v=math.sqrt(8*kB*T/(math.pi*mg*amu)); return n*v*math.pi*R*R
for rho,R,dx in [(3515,0.5e-6,150e-9),(3515,1e-6,200e-9),(3515,1e-6,1e-6),(8570,1e-6,1e-6)]:
    m=4/3*math.pi*R**3*rho; print("  rho",rho,"R",R,"dx",dx," m",m," G_DP",EG(m,R,dx)/hbar," gas(1e-14,4K)",gas(1e-14,4,R))
m1=4/3*math.pi*1e-18*3515; m5=4/3*math.pi*0.125e-18*3515
print("  DP ratio fixed dx=10nm:",EG(m1,1e-6,1e-8)/EG(m5,0.5e-6,1e-8)," author's (200 vs 150nm):",EG(m1,1e-6,2e-7)/EG(m5,0.5e-6,1.5e-7))
# CSL independent
def ff(x): return 1-x*x/10 if x<1e-3 else 3*(math.sin(x)-x*math.cos(x))/x**3
def csl(m,R,dx,lam=1e-16,rc=1e-7):
    N=m/1.6726e-27; al=R/rc; be=dx/rc
    I,_=quad(lambda u:4/math.sqrt(math.pi)*u*u*math.exp(-u*u)*ff(u*al)**2*(1-math.sin(u*be)/(u*be)),0,9,limit=500)
    return lam*N*N*I
print("  CSL GRW R=1um dx=1um diamond:",csl(4/3*math.pi*1e-18*3515,1e-6,1e-6))
print("== F75 sidereal contrast, generic weights")
def contrast(w,lat=45):
    a=math.radians(318);d=math.radians(48);ph=math.radians(lat);P=[]
    for H in np.linspace(0,2*math.pi,400,endpoint=False)-a:
        uE=-math.cos(d)*math.sin(H); uN=math.sin(d)*math.cos(ph)-math.cos(d)*math.sin(ph)*math.cos(H)
        uZ=math.sin(d)*math.sin(ph)+math.cos(d)*math.cos(ph)*math.cos(H)
        vx,vy,vz=uZ,uE,uN; P.append(w[0]*vx*vx+w[1]*vy*vy+w[2]*vz*vz)
    P=np.array(P); return (P.max()-P.min())/(P.max()+P.min())
for w in [(1/3,1/3,1/3),(0.5,0.5,0),(0.5,0,0.5),(0,0.5,0.5),(1,0,0),(0,1,0)]: print("  w",w,"contrast",contrast(w))
print("== F76 constant predictor")
exp={104:1.50,106:1.38,108:1.35,110:1.30,112:1.31,114:1.33,116:1.24,118:1.27,120:1.31,122:1.34,124:1.31,126:1.24,128:1.19,130:1.07,134:0.72}
v=np.array(list(exp.values())); print("  mean",v.mean()," RMS const",math.sqrt(((v-v.mean())**2).mean()))
print("== F77 UCB2000 ellipticity")
for sig in [0.1]:
    Q22=2.4e38*(sig/1e-2)*(12.96/10)**6.26*(1.4/1.4)**-1.2
    eps=math.sqrt(8*math.pi/15)*Q22/1.45e45; print("  UCB eps=",eps)
    Gc=6.674e-8;c=2.998e10;d=3.086e21
    print("  h0(200Hz,1kpc) UCB:",4*math.pi**2*Gc*1.45e45*eps*200**2/(c**4*d), " with eps 7.83e-5:",4*math.pi**2*Gc*1.45e45*7.83e-5*200**2/(c**4*d))
print("== F79A")
m=4/3*math.pi*1e-18*8570; print("  m=",m,"kg =",m/amu,"amu; ratio to diamond",(8570/3515)**2)
w=2*math.pi*100; s0=math.sqrt(hbar/(2*m*w)); print("  sigma0",s0," coh length after 0.1s",s0*w*0.1," t for 1um",1e-6/(s0*w))
for att in [1,1e-2,1e-3,1e-4,1e-6,1e-8]:
    gm=5258*att; print("  atten",att," SNR=",EG(m,1e-6,1e-6)/hbar/(gas(1e-14,4,1e-6)+gm))
print("  RRR100 Cu x100 sigma: atten needed for SNR>3:", (EG(m,1e-6,1e-6)/hbar/3-gas(1e-14,4,1e-6))/(5258*100))
print("== F79B BCS-Leggett unitarity")
def eqs(p):
    mu,D=p
    f1=quad(lambda x: x*x*(1/x/x - 1/math.sqrt((x*x-mu)**2+D*D)),0,200,limit=400)[0]
    f2=quad(lambda x: x*x*(1-(x*x-mu)/math.sqrt((x*x-mu)**2+D*D)),0,200,limit=400)[0]-2/3
    return [f1,f2]
print("  (mu/EF, Delta/EF)=",fsolve(eqs,[0.6,0.7]))
