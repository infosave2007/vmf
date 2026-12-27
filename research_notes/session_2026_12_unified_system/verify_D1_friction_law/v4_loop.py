"""V5. One-loop potential in P and f_NL. After the field phi has left the well only its kinetic energy matters: phi^2/2 ~ a^-6, radiation R a^-4, chi with F=1.
chi dominates before the decay, so R_final ~ X^(4/3), N=ln(X)/3 (+const); X=comoving mass density. delta-N: f_NL=5/6 N''/N'^2."""
import os, json, math
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__)); pi = math.pi; MP, EB = 2.435e18, 2.2e16; UPL = (EB/MP)**2
def V1(d, al, mp, M=.25, mu=1., maj=0):
    """V_loop/(m^2 delta^2/2); Dirac: -4/(64 pi^2) mm^4 ln(mm^2/mu^2), mm^2=M^2+y^2 d^2, constant and delta^2 terms removed; units m=1"""
    y2 = (16 if maj else 8)*pi*al; g = 2 if maj else 4; x = y2*(d/mp)**2; M2 = M*M; L = lambda z: np.log(z/mu**2)
    return -g/64/pi**2*((M2+x)**2*L(M2+x)-M2**2*L(M2)-x*(2*M2*L(M2)+M2))/((d/mp)**2/2)
def dV(d, al, mp, **k):  # derivative of delta^2/2*(1+V1), units m^2
    h = 1e-4*abs(d)+1e-14; f = lambda z: z*z/2*(1+V1(z, al, mp, **k)); return (f(d+h)-f(d-h))/2/h
def X(c0, mc, lam, eps=.1):
    """units: time 1/m, rho in m^2 M_Pl^2. a=1 at the bounce where rho_kin=1 (E_b^4): kinetic = a^-6/m^2(code), radiation = eps*hbar a^-4/m^2"""
    hb = UPL**2; mp = mc*UPL; rot = 1/mc**2
    def f(n, y):
        c, z = y; w = z*math.exp(-3*n); U = c*c/2*(1+(V1(c, lam, mp, **KW) if lam and abs(c) > 1e-12 else 0)); H = math.sqrt((rot*(math.exp(-6*n)+eps*hb*math.exp(-4*n))+w*w/2+U)/3); return [w/H, -math.exp(3*n)*(dV(c, lam, mp, **KW) if lam and abs(c) > 1e-12 else c)/H]
    n0 = -math.log(mc)/3-3; e = lambda n, y: math.sqrt((rot*(math.exp(-6*n)+eps*hb*math.exp(-4*n))+(y[1]*math.exp(-3*n))**2/2+y[0]**2/2)/3)-1/400
    e.terminal = True; r = solve_ivp(f, (n0, 60), [c0, 0.], method="DOP853", rtol=1e-11, atol=1e-13, events=e); n = r.t[-1]; c, z = r.y[:, -1]; w = z*math.exp(-3*n)
    H = 1/400.; A = math.exp(3*n); rk = rot*math.exp(-6*n); rr = rot*eps*hb*math.exp(-4*n); Hd = -(2*rk+w*w+4/3*rr)/2; O2 = 1-2.25*H*H-1.5*Hd; E = c*c/2*(1+(V1(c, lam, mp, **KW) if lam else 0)); return A*((w+1.5*H*c)**2/2+E+(O2-1)*c*c/2)/math.sqrt(O2)
def fnl(mc, lam, h=.01):
    N = [math.log(X(.5+j*h, mc, lam))/3 for j in (-2, -1, 0, 1, 2)]; N1 = (N[0]-8*N[1]+8*N[3]-N[4])/12/h; N2 = (-N[0]+16*N[1]-30*N[2]+16*N[3]-N[4])/12/h/h; return N1, 5/6*N2/N1**2
KW = {}; out = {"limits": [], "fNL": []}
for mc in (1e-14, 3.6e-14, 1.3e-13):
    mp = mc*UPL; q = {}
    for nm, k in dict(main={}, Majorana=dict(maj=1), subtraction_at_M_N=dict(mu=.25), M_N_0p45=dict(M=.45), M_N_0p1=dict(M=.1)).items(): q[nm] = brentq(lambda l: V1(.5, 10**l, mp, **k)+.1, -24, -15.5); q[nm] = 10**q[nm]/mp
    q["quartic_zero_at_y_delta0"] = 10**brentq(lambda l: V1(.5, 10**l, mp, mu=math.sqrt(8*pi*10**l)*.5/mp)+.1, -22, -14)/mp if V1(.5, 1e-15, mp, mu=math.sqrt(8*pi*1e-15)*.5/mp) < -.1 else None
    y = math.sqrt(8*pi*.0353*mp); out["limits"].append(dict(m=mc, alpha_max_MPl_over_m=q, alpha_max=q["main"]*mp, leading_log_check=16*q["main"]**2*.25*math.log(math.sqrt(8*pi*q["main"]*mp)*.5/mp))); print(out["limits"][-1])
for mc, als in ((1e-14, (0, 1e-20, 1.6e-20, 2e-20, 2.9e-20, 3e-20)), (1.3e-13, (0, 2.1e-19, 3.9e-19))):
    b = None
    for al in als:
        n1, f = fnl(mc, al); b = b or (n1, f); out["fNL"].append(dict(m=mc, alpha=al, correction=float(V1(.5, al, mc*UPL)) if al else 0., N1=n1, fNL=f, fNL_change=f/b[1]-1, A_s_change=(n1/b[0])**2-1)); print(out["fNL"][-1], flush=True)
KW = dict(mu=math.sqrt(8*pi*3e-20)*.5/(1e-14*UPL)); n1, f = fnl(1e-14, 8e-20); out["fNL_quartic_zero_at_large_scale"] = dict(alpha=8e-20, correction=float(V1(.5, 8e-20, 1e-14*UPL, **KW)), fNL=f); print(out["fNL_quartic_zero_at_large_scale"])
json.dump(out, open(os.path.join(HERE, "v4_loop.json"), "w"), indent=0, default=float)
