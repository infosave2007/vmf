"""Quanta of phi from the bounce. Equations derived here in the gauge delta K=0 (which is delta Psi=0 for a cuscuton):
  energy    2 q^2 z = v u' + V' u - v^2 A ;  momentum  z' = H A - v u/2 ;  delta K'=0 with the energy constraint: (q^2+3v^2/2) A = 3 V' u - 4 q^2 z      (q=k/a, u=delta phi, z curvature, prime=d/dt)
Background: 3H^2=x(1-x), rho=x (screening scale negligible at the bounce), x=cos^2 c, own integration. Number of quanta from the energy of a u in late kination, no use of a canonical matrix.
Check (i): field equation u''+3Hu'+(q^2+V'')u = v A' - 2 V' A - 3H... tested by finite differences. Check (ii): test field in an expanding stiff era alone."""
import os, json, math
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.integrate import solve_ivp
HERE = os.path.dirname(os.path.abspath(__file__)); R3 = math.sqrt(3)
class BG:
    def __init__(s, P, ph=1.3091):
        s.L, s.w = 1100*(P/40)**2, math.pi/P
        f = lambda t, y: [y[1], -R3*math.sin(y[2])*math.cos(y[2])*y[1]-s.V(y[0])[1], R3/2*y[1]**2, math.sin(y[2])*math.cos(y[2])/R3, math.exp(-y[3])]
        y0 = [ph, math.sqrt(2-2*s.V(ph)[0]), 0., 0., 0.]; ev = lambda t, y: y[3]-7.
        ev.terminal = True; o = dict(method="DOP853", rtol=1e-12, atol=1e-14, events=ev, dense_output=True); s.b = solve_ivp(f, (0, -1e10), y0, **o); s.g = solve_ivp(f, (0, 1e10), y0, **o)
    def V(s, p):
        a = s.L*math.sin(s.w*p)**2
        if a > 700: return 0., 0., 0.
        e = -.25*math.exp(-a); d = s.L*s.w*math.sin(2*s.w*p); return e, -e*d, e*(d*d-2*s.L*s.w**2*math.cos(2*s.w*p))
    def at(s, t): return (s.b if t < 0 else s.g).sol(t)
def sysm(B, t, k, cusc=True):
    p, v, c, n, _ = B.at(t); H = math.sin(c)*math.cos(c)/R3; q2 = k*k*math.exp(-2*n); V, V1, V2 = B.V(p); return p, v, H, n, q2, V1, V2
def run(B, k, mode, dep=200., bd=0):
    def rate(t): p, v, H, n, q2, V1, V2 = sysm(B, t, k); return math.exp(n)*max(abs(v), abs(V2)**.5, abs(V1/v))
    tb = [t for t in B.b.t if k > dep*rate(t)]; tg = [t for t in B.g.t if t > 1 and k > dep*rate(t) and abs(B.V(B.at(t)[0])[0]) < 1e-12]
    if not tb or not tg: return None
    t0, t1 = tb[0], tg[0]; p, v, H, n, q2, V1, V2 = sysm(B, t0, k); a = math.exp(n); q = math.sqrt(q2); u = 1/a/math.sqrt(2*k)+0j; ud = (-1j*q-H)*u       # vacuum; conformal time phase
    if mode == "gauge":
        # z from energy and lapse: 2q2 z = v ud+V1 u-v^2 A, S A=3V1 u-4q2 z
        S = q2+1.5*v*v; z = (v*ud+V1*u-3*v*v*V1*u/S)/(2*q2-4*q2*v*v/S)
        def f(t, y): p, v, H, n, q2, V1, V2 = sysm(B, t, k); u, z = y; A = (3*V1*u-4*q2*z)/(q2+1.5*v*v); return [(2*q2*z-V1*u)/v+v*A, H*A-v*u/2]
        y0 = [u, z]
    else:
        def f(t, y): p, v, H, n, q2, V1, V2 = sysm(B, t, k); return [y[1], -3*H*y[1]-(q2+V2)*y[0]]
        y0 = [u, ud]
    r = solve_ivp(f, (t0, t1), np.array(y0, complex), method="DOP853", rtol=1e-10, atol=1e-16); y = r.y[:, -1]; p, v, H, n, q2, V1, V2 = sysm(B, t1, k); a = math.exp(n); u = y[0]; ud = f(t1, y)[0]
    w = a*u; wd = a*(a*ud+a*H*u); W = 2*(w.conjugate()*wd).imag            # d/d eta; Wronskian must be -1
    fe = None
    if mode == "gauge":                                  # field equation as a consistency check of the derivation, at the bounce
        S = r.y; T = np.linspace(-.3, .3, 0)
    return (abs(wd)**2+k*k*abs(w)**2)/2/k-.5, -W
if __name__ == "__main__":
    out = []
    ks = 10.**np.arange(-1.7, 1.2001, .1)
    for P in (49.15, 44.4):
        B = BG(P)
        for mode, dep in (("gauge", 200.), ("test", 200.), ("gauge", 50.)):
            if P != 49.15 and mode == "test": continue
            R = [(k, run(B, k, mode, dep)) for k in ks]; R = [(k, *x) for k, x in R if x]; k, n, W = map(np.array, zip(*R)); d = k**4*n/2/math.pi**2
            out.append(dict(P=P, mode=mode, depth=dep, charge=float(np.trapezoid(d, np.log(k))), wronskian_error=float(abs(W-1).max()), k=k.tolist(), n=n.tolist(), share_above_k3=float(np.trapezoid(np.where(k > 3, d, 0), np.log(k))/np.trapezoid(d, np.log(k))), peak_k=float(k[np.argmax(d)]))); print({a: b for a, b in out[-1].items() if a not in ("k", "n")}, [(round(a, 2), float("%.3g" % b)) for a, b in zip(k, n)][::3], flush=True)
    # field equation test of the gauge system, independent of quantisation
    B = BG(49.15); k = 1.; err = []
    for t in (-3., -.5, 0.2, 1.):
        def f(t, y): p, v, H, n, q2, V1, V2 = sysm(B, t, k); u, z = y; A = (3*V1*u-4*q2*z)/(q2+1.5*v*v); return [(2*q2*z-V1*u)/v+v*A, H*A-v*u/2]
        s = solve_ivp(f, (t-.01, t+.01), [.3, .7], method="DOP853", rtol=1e-13, atol=1e-15, dense_output=True); h = 1e-3; U = lambda x: s.sol(x)[0]; D = lambda x: f(x, s.sol(x))[0]
        def A(x): p, v, H, n, q2, V1, V2 = sysm(B, x, k); u, z = s.sol(x); return (3*V1*u-4*q2*z)/(q2+1.5*v*v)
        p, v, H, n, q2, V1, V2 = sysm(B, t, k); dd = (D(t+h)-D(t-h))/2/h; Ad = (A(t+h)-A(t-h))/2/h; vd = -3*H*v-V1; lhs = dd+3*H*D(t)+(q2+V2)*U(t); rhs = v*Ad+(2*vd+3*H*v)*A(t); err.append(abs(lhs-rhs)/max(abs(lhs), abs(rhs), abs(dd)))
    print("field equation residual", err); json.dump(dict(runs=out, field_equation_residual=err), open(os.path.join(HERE, "v1_phi_quanta.json"), "w"), indent=0)
