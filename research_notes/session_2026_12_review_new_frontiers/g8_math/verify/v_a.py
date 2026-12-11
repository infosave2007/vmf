import math, numpy as np, sympy as sp
from scipy.special import ive
from scipy.linalg import eigh, eigvalsh
print("=== F118 analytic")
# code ODE p=1: dZ = Z^2 - 0.5 Z (1+Z^2/25): fixed point
Z=np.roots([-0.5/25,1.0,-0.5,0]); print("code p=1 fixed points",sorted(Z.real))
# code p=0: dZ = Z^2 - 0.5 Z^(4/3); blowup time from Z0=5 by quadrature
from scipy.integrate import quad
t=quad(lambda z:1/(z*z-0.5*z**(4/3)),5,np.inf)[0]; print("code p=0 t* =",round(t,4))
# paper ODE: Cs=0.5 nu0=0.1 Lam=1, p=0: 0.4Z^2-0.1Z
t=quad(lambda z:1/(0.4*z*z-0.1*z),5,np.inf)[0]; print("paper p=0 t* =",round(t,4))
print("paper p=1 fixed pts",sorted(np.roots([-0.1,0.5,-0.1,0]).real), " Cs*Lam^4/nu0 =",0.5*1/0.1)
# standard 3D enstrophy estimate dZ/dt <= c Z^3/nu^3 ; with cubic damping -k Z^3, sign is c/nu^3 - k: not unconditional
Zs,c,k=sp.symbols('Z c k',positive=True); print("std-estimate lim (cZ^3 - kZ^3)/Z^3 =",sp.limit((c*Zs**3-k*Zs**3)/Zs**3,Zs,sp.oo))
print("=== F119")
lw,W0=1.05,859.0
print("m_W=sqrt(2 lam)W0=",math.sqrt(2*lw)*W0, " q_phi*W0=",782.6/859*859)
def tm(N,beta,am):
    th=np.linspace(-np.pi,np.pi,N,endpoint=False); d=th[:,None]-th[None,:]
    K=np.exp(-beta*(1-np.cos(d))-0.5*am**2*((1-np.cos(th[:,None]))+(1-np.cos(th[None,:]))))
    e=np.sort(eigvalsh(K))[::-1]; return -math.log(e[1]/e[0])
for b in (20,100): print(f"free rotor beta={b}: TM gap {tm(128,b,0):.6f}  exact -ln(I1/I0)={-math.log(ive(1,b)/ive(0,b)):.6f}  1/(2beta)={1/(2*b):.6f}")
print("rotor+pot beta=20 a_m0=0.5 gap", round(tm(128,20,0.5),6), " HO estimate a_m0/sqrt(beta)=",0.5/math.sqrt(20))
m=0.7826
for a in (0.5,0.25,0.125,0.0625):
    b=1/(0.1*a); g1=tm(256,b,m*a)/a
    am=math.sqrt(b)*a*m; g2=tm(256,b,am)/a
    print(f"a={a}: code scaling m_lat={g1:.4f} GeV (pred m*sqrt(0.1a)={m*math.sqrt(0.1*a):.4f});  consistent scaling a_m0=sqrt(beta) a m -> m_lat={g2:.4f} GeV")
print("=== F120")
import mpmath as mp
g=np.array([float(mp.zetazero(n).imag) for n in range(1,101)])
def rmean(E):
    s=np.diff(np.sort(E)); r=np.minimum(s[1:],s[:-1])/np.maximum(s[1:],s[:-1]); return r.mean(), r.std()/math.sqrt(len(r))
print("zeta <r>, SE",rmean(g))
# Lanczos: build a Jacobi (1D nearest-neighbour, discrete Schrodinger) operator with EXACTLY these 100 levels
rng=np.random.default_rng(1); v=np.ones(100)/10; A=np.diag(g)
n=100; Q=np.zeros((n,n)); al=np.zeros(n); be=np.zeros(n-1); q=v/np.linalg.norm(v); Q[:,0]=q
for j in range(n):
    w=A@Q[:,j]; al[j]=Q[:,j]@w; w-=al[j]*Q[:,j]
    if j>0: w-=be[j-1]*Q[:,j-1]
    w-=Q[:,:j+1]@(Q[:,:j+1].T@w)
    if j<n-1: be[j]=np.linalg.norm(w); Q[:,j+1]=w/be[j]
J=np.diag(al)+np.diag(be,1)+np.diag(be,-1); ev=eigvalsh(J)
print("1D Jacobi operator: max|eig - gamma| =",np.max(abs(ev-g)), " <r>=",rmean(ev)[0])
print("GUE <r> (Atas 2013) 0.5996, GOE 0.5307, Poisson 0.3863")
print("=== F121")
r,M,l=sp.symbols('r M l',positive=True); th,ph,tt=sp.symbols('theta phi t')
f=1-2*M*r**2/(r**3+2*M*l**2)
# Kretschmann for f(r) static spherical: K = f''^2 + 4 f'^2/r^2 + 4 (1-f)^2/r^4
K=sp.diff(f,r,2)**2+4*sp.diff(f,r)**2/r**2+4*(1-f)**2/r**4
print("K(0)=",sp.simplify(sp.limit(K,r,0)))
Rs=-sp.diff(f,r,2)-4*sp.diff(f,r)/r+2*(1-f)/r**2
print("R(0)=",sp.simplify(sp.limit(Rs,r,0)))
mfun=M*r**3/(r**3+2*M*l**2); print("m''=0 at", sp.solve(sp.Eq(sp.factor(sp.diff(mfun,r,2)).as_numer_denom()[0]/r,0),r))
Kn=sp.lambdify((r,M,l),K,'numpy')
for Mv in (0.5,1,5,100):
    rr=np.logspace(-4,2,20000); kk=Kn(rr,Mv,0.8); print(f"M={Mv}: max K/K(0)={kk.max()/(24/0.8**4):.4f} at r={rr[kk.argmax()]:.4g}")
