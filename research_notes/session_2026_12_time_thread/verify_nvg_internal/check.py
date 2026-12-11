import sympy as sp, numpy as np, math
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
X,eps,mu,x,Q,K,k=sp.symbols('X epsilon mu2 x Q K k',positive=True)
# C8
P=-mu*sp.sqrt(2*X)+eps*X/2
PX=sp.diff(P,X); kin=sp.simplify(PX+2*X*sp.diff(P,X,2))
cs2=sp.simplify(PX/kin)
print("C8 kinetic:",kin," cs2:",cs2, " equals claim:",sp.simplify(cs2-(1-2*mu/(eps*sp.sqrt(2*X))))==0)
P0=-mu*sp.sqrt(2*X); print("pure kinetic:",sp.simplify(sp.diff(P0,X)+2*X*sp.diff(P0,X,2)))
# author's flat reconstruction: chi_dot = 2 x Q / mu2
cs2_sol=sp.simplify(cs2.subs(X,(2*x*Q/mu)**2/2)); print("cs2 on solution:",cs2_sol)
rc=sp.symbols('rho_c',positive=True)
print("radiation Q=4/3 rc x:",sp.simplify(cs2_sol.subs(Q,sp.Rational(4,3)*rc*x)), " limit x->0:",sp.limit(cs2_sol.subs(Q,sp.Rational(4,3)*rc*x),x,0))
# redundancy: chi = Psi/mu2 -> L = -sqrt(2X_Psi) + (eps/mu2^2) X_Psi/2
XP=sp.symbols('X_Psi',positive=True)
print("rescaled L:",sp.simplify(P.subs(X,XP/mu**2)))
# field enthalpy 2X P_X, NEC at bounce
print("field enthalpy:",sp.factor(sp.simplify(2*X*PX)))
# C9
A=x*(1-x)/3
N=A*K**2+2*x**2*(2*x+1)*K+x**3*(2+(1-x)*(8*x+1))
D=A*K**2+2*x**2*K+3*x**3*(x+1)
c9=sp.simplify((N/D).subs(x,1)); print("C9 x=1:",c9, sp.limit(c9,K,0), sp.limit(c9,K,sp.oo))
print("x<1 K->oo:",sp.limit(N/D,K,sp.oo))
f=sp.lambdify((x,K),N/D)
r=minimize_scalar(lambda lk:-f(0.9,10**lk),bounds=(-3,4),method='bounded'); print("x=0.9 max cs",math.sqrt(-r.fun),"K",10**r.x)
# group velocity at fixed x (frozen background): omega^2=cs2(K) K, K=k^2
om2=(N/D)*K
vg2expr=sp.simplify(sp.diff(om2,K)**2/(om2/K))  # vg = d om^2/dK / vp
g=sp.lambdify((x,K),sp.sqrt(vg2expr))
for xv in (1.0,0.95,0.9,0.5):
    Ks=np.geomspace(1e-4,1e8,200001); vg=g(xv,Ks); vp=np.sqrt(f(xv,Ks)); i=np.argmax(vg)
    print(f"x={xv}: max vg={vg[i]:.4f} at K={Ks[i]:.3g}, vg(Kmax)={vg[-1]:.4f}; max vp={vp.max():.4f}")
# global sup of vp over x in (0,1)
best=max((math.sqrt(f(xv,Kv)),xv,Kv) for xv in np.linspace(0.5,0.9999,400) for Kv in np.geomspace(1e-2,1e8,400)); print("sup vp sample:",best)
# adiabaticity / front advance: tau=t*sqrt(3e), x=1/(1+tau^2); physical time t in 1/sqrt(e); K uses physical k/a.
# advance Delta = int (cs-1) dt = int (cs-1) dtau/sqrt3 ; compare to wavelength 2pi/sqrt(K) (units 1/sqrt(e)).
for Kb in (1,10,1e2,1e3,1e4,1e6):
    def integrand(tau):
        xv=1/(1+tau*tau); a=(1+tau*tau)**(1/6); Kv=Kb/a**2
        return (math.sqrt(f(xv,Kv))-1)/math.sqrt(3)
    lo=quad(integrand,-50,50,limit=2000,points=[0])[0]
    print(f"K_b={Kb:g}: net advance over bounce = {lo:.4g}  (units Mpl/sqrt(rho_c)); wavelength={2*math.pi/math.sqrt(Kb):.4g}; ratio={lo/(2*math.pi/math.sqrt(Kb)):.3g}")
# omega vs background rate: at bounce, rate of change of x ~ sqrt(3e); omega = cs sqrt(K) (in sqrt(e)) -> adiabatic iff sqrt(K)>>sqrt3
