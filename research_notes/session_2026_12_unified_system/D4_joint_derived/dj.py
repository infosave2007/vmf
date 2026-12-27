"""Common part of block D4. Joint solution from verify_C4_joint_point/own.py with the charge of the phi quanta added to the radiation after the bounce; own mode equation for delta with a mass of delta after the release.
alpha = full Gamma/m at the final m. Units of k, mu and time after the release: H_0."""
import os, sys, json, math, pickle
sys.dont_write_bytecode = True; os.environ["OMP_NUM_THREADS"] = "1"
D4 = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(D4); sys.path.insert(0, os.path.join(ROOT, "verify_C4_joint_point"))
import own
from own import *
from scipy.interpolate import CubicSpline
D4 = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(D4); CACHE = os.path.join(os.environ["UNI_SCRATCH"], "work_d_joint")
UNIT = 2.2e16**2/MP; UPL = (2.2e16/MP)**2; QPHI = 1.22; ALL = sorted(FITS); D1 = [f for f in ALL if f.endswith("d1")]
_t = [r for r in json.load(open(os.path.join(ROOT, "verify_C4_joint_point", "u1_quanta.json"))) if r[0] == "main" and r[3]]; _x, _y = np.log([r[1] for r in _t]), np.log([r[2] for r in _t])
qchi = lambda C: exp(np.interp(log(C), _x, _y))
def joint(m, al, fit, q=QPHI, **kw):
    """solved cycle, cached"""
    os.makedirs(CACHE, exist_ok=True); f = os.path.join(CACHE, "J_%.4g_%.4g_%s_%g%s.pkl" % (m, al, fit, q, "".join("_%s%s" % z for z in kw.items())))
    if os.path.exists(f): return pickle.load(open(f, "rb"))
    J = Joint(fit, m, al, lambda C: qchi(C)+q, .01544, **kw); pickle.dump(J, open(f, "wb")); return J
_Q = {}
def squeeze(x2):
    """u''+(s^6+x2)u=0 (end of the quintic window) from the heavy vacuum to s=0, units wn: <uu>, <vv>, <uv>"""
    s0 = 8.; w = lambda s: sqrt(s**6+x2); w0 = w(s0); g = 3*s0**5/w0/w0/2                # u ~ w^-1/2, dw/dt=-dw/ds
    y = solve_ivp(lambda t, y: [y[2], y[3], -((s0-t)**6+x2)*y[0], -((s0-t)**6+x2)*y[1]], (0, s0), [1., 0., g, -w0], method="DOP853", rtol=1e-10, atol=1e-12).y[:, -1]/sqrt(2*w0); return y[0]**2+y[1]**2, y[2]**2+y[3]**2, y[0]*y[2]+y[1]*y[3]
def sq_factor(x):
    if "g" not in _Q: X = np.geomspace(1e-3, 12, 70); q = np.array([squeeze(a*a) for a in X]); _Q["g"] = (np.log(X), np.log(X*q[:, 0]+q[:, 1]/X)); _Q["0"] = squeeze(0.)
    q = _Q["0"]; X, F = _Q["g"]; return q[0]*x+q[1]/x if log(x) < X[0] else 1. if log(x) > X[-1] else exp(np.interp(log(x), X, F))
class Noise:
    def __init__(s, J, n=5000):
        M = J.mod(); s.J = J; s.H0 = J.H0; p = np.concatenate([np.linspace(J.pr, J.pr+.6, n//4), np.linspace(J.pr+.6, J.pb-1e-4, n)[1:]]); Z = np.array([J.bg(q) for q in p]); L = np.array([M.lnF(q) for q in p]); s.l0 = M.lnF(J.pr)[0]
        s.p, s.lv, s.h, s.e = p, Z[:, 0]-log(s.H0), Z[:, 1]/s.H0, Z[:, 2]-(J.nr-J.nb); s.L = L[:, 0]-s.l0; s.g = 1.5*s.h+L[:, 1]*np.exp(s.lv)/2; s.sp = CubicSpline(p, np.array([s.lv, s.e, s.L]).T); s.R = np.maximum.accumulate(np.maximum(abs(s.h), abs(s.g)))
        s.W = (M.OFF[1]-M.OFF[0])/J.vr*s.H0; s.m0 = J.m/s.H0; s.wn = (10*s.m0/s.W**3)**.25; s.k2 = J.k2()/s.H0; s.pre = J.hb*s.H0**2*exp(-s.l0)/2/pi**2; s.T = J.Tr_H0
        s.nu_h = 5.3e-4/.05*exp(-(J.nr-J.N0))                                     # momentum over mass of the heaviest relic neutrino at the release
    def mu2(s, e, mu, const): a = np.exp(e); return mu*abs(mu)*(1. if const else a**-3*np.sqrt((1+s.nu_h**2)/(1+(s.nu_h/a)**2)))
    def power(s, k, mu=0., const=False):
        """k^3 |chi|^2/2pi^2 at the bounce; mu at the release"""
        w2 = k*k*np.exp(-2*s.e)+s.mu2(s.e, mu, const); w = np.sqrt(np.maximum(w2, 1e-300)); bad = (w < 150*s.R) | (w2 <= 0); x2 = (k*k+mu*abs(mu))/s.wn**2
        if not bad[0]:
            i = max(int(np.argmax(bad))-1, 0) if bad.any() else len(w)-1; E, L = s.e[i], s.L[i]; A = exp(-L/2-1.5*E)/sqrt(2*w[i]); f = sq_factor(sqrt(x2))
            if i >= len(w)-3: return s.pre*k**3*A*A*f
            j = min(i+1, len(w)-1); wd = (w[j]-w[i-1 if i else 0])/(s.p[j]-s.p[i-1 if i else 0])*exp(s.lv[i])/w[i]/2; Y = [A, 0.]; V = exp(L+3*E); start = [(A, -(s.g[i]+wd)*A*V), (0., -w[i]*A*V)]; cov = (1., 1., 0.)
        else: i = 0; start = [(1., 0.), (0., 1.)]; u, v, c = squeeze(x2) if x2 > 1e-10 else _Q.get("0") or squeeze(0.); cov = (u/s.wn, v*s.wn, c); f = 1.
        sc = max(abs(start[0][1]), abs(start[1][1])); mu_ = mu
        def rhs(q, y): lv, E, L = s.sp(q); a = sc*exp(-3*E-L-lv); b = -(k*k*exp(E+L-lv)+s.mu2(E, mu_, const)*exp(3*E+L-lv))/sc; return [a*y[1], b*y[0], a*y[3], b*y[2]]
        y0 = np.array([start[0][0], start[0][1]/sc, start[1][0], start[1][1]/sc]); r = solve_ivp(rhs, (s.p[i], s.p[-1]), y0, method="LSODA", rtol=1e-7, atol=1e-10*max(abs(y0).max(), 1e-300)).y[:, -1]
        return s.pre*k**3*f*(cov[0]*r[0]**2+cov[1]*r[2]**2+2*cov[2]*r[0]*r[2])
    def spread(s, mu=0., const=False, full=False, nk=(34, 40, 40)):
        K = np.concatenate([np.geomspace(1.5e-3, 1, nk[0])[:-1], np.geomspace(1, 60, nk[1]), np.geomspace(60, s.k2, nk[2])[1:]]); P = np.array([np.mean([s.power(k*z, mu, const) for z in ((.985, 1.015) if .7 < k < max(60., 5*abs(mu)) else (1.,))]) for k in K]); r = sqrt(np.trapezoid(P, np.log(K)))/.5; return (r, K, P) if full else r
def save(name, d): json.dump(slim(d), open(os.path.join(D4, name), "w"), indent=0)
def slim(x): return {str(k): slim(v) for k, v in x.items()} if isinstance(x, dict) else [slim(v) for v in x] if isinstance(x, (list, tuple, np.ndarray)) else x if isinstance(x, (bool, str, int)) or x is None else bool(x) if isinstance(x, np.bool_) else float("%.6g" % x)
