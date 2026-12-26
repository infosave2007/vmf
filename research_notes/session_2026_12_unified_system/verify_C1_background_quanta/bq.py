"""Own background through contraction, bounce, kination with phi as the clock, and own mode solver.
u=z chi, w=z chi'/k, z=a sqrt F: u+iw=2A e^{-ik eta}, u-iw=2B e^{ik eta}; A'=g B e^{2ik eta}, B'=g A e^{-2ik eta}, g=z'/z; n=|B|^2.
Shapes of F are coded here again from the action. No import from the builder."""
import json, math, os, sys
sys.dont_write_bytecode = True
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
Q5 = (lambda t: t**3*(10-15*t+6*t*t), lambda t: 30*t*t*(1-t)**2)
Q3 = (lambda t: t*t*(3-2*t), lambda t: 6*t*(1-t))
def step(x, a, b, s=Q5):
    t = np.clip((x-a)/(b-a), 0, 1); return s[0](t), s[1](t)/(b-a)
class Track:
    """d=phi-P. a=1 at the bounce. V=-Ve exp(-1100 q^2 sin^2(pi d/P)), rho=v^2/2+V, x=rho=cos^2 c."""
    def __init__(s, P=43.6, d0=-6.3, v0=None, dmax=28., Ve=.25):
        s.P = P; L0 = 1100*(P/40)**2; w = math.pi/P; s.L0, s.w = L0, w
        def V(d):
            e = Ve*math.exp(-L0*math.sin(w*d)**2); return -e, e*L0*w*math.sin(2*w*d)
        d0 = d0*P/40
        v0 = v0 or 2*math.sqrt(-V(d0)[0])
        r3 = math.sqrt(3)
        def f1(d, y, sg):      # y=ln v, n, eta
            v = math.exp(y[0]); U, Up = V(d); r = max(v*v/2+U, 0.); H = sg*math.sqrt(r*(1-r)/3) if r < 1 else 0.
            return [(-3*H*v-Up)/v/v, H/v, math.exp(-y[1])/v*1.]
        ev = lambda d, y: math.exp(2*y[0])/2+V(d)[0]-.3
        ev.terminal = True
        # eta of the early part is huge; it is accumulated backwards afterwards
        a = solve_ivp(lambda d, y: f1(d, [y[0], y[1], 0], -1)[:2], (d0, 10), [math.log(v0), 0.], method="DOP853", rtol=1e-12, atol=1e-12, events=ev, max_step=.02, dense_output=True)
        d1 = a.t[-1]; v = math.exp(a.y[0, -1])
        c = -math.acos(math.sqrt(v*v/2+V(d1)[0]))
        def f2(d, y):          # y=ln v, c, n, eta
            v = math.exp(y[0]); H = math.sin(y[1])*math.cos(y[1])/r3; return [(-3*H*v-V(d)[1])/v/v, r3/2*v, H/v, math.exp(-y[2])/v]
        ez = lambda d, y: y[1]
        ez.terminal = False
        e2 = lambda d, y: y[1]-1.
        e2.terminal = True
        b = solve_ivp(f2, (d1, 20), [a.y[0, -1], c, 0., 0.], method="DOP853", rtol=1e-12, atol=1e-13, events=[ez, e2], max_step=.02, dense_output=True)
        s.phase = float(b.t_events[0][0]); nb, eb = b.sol(s.phase)[2:4]; s.err = abs((math.exp(2*b.y[0, -1])/2+V(b.t[-1])[0])/math.cos(1.)**2-1)
        d2 = b.t[-1]; g = solve_ivp(lambda d, y: f1(d, y, 1), (d2, dmax), [b.y[0, -1], b.y[2, -1]-nb, 0.], method="DOP853", rtol=1e-12, atol=[1e-13, 1e-13, 1e-9], max_step=.05, dense_output=True)
        da = np.linspace(d0, d1, 24001); la, na = a.sol(da); na = na-na[-1]-nb
        fm = lambda d: (lambda q: np.exp(-q[0]-(q[1]-a.y[1, -1]-nb)))(a.sol(d)); h = np.diff(da); z = h/6*(fm(da[:-1])+4*fm((da[1:]+da[:-1])/2)+fm(da[1:])); ea = -np.append(np.cumsum(z[::-1])[::-1], 0)
        db = np.linspace(d1, d2, 6001)[1:]; lb, cb, nbb, etb = b.sol(db); dg = np.linspace(d2, dmax, 28001)[1:]; lg, ng, eg = g.sol(dg)
        # eta=0 at the bounce; a during b is scaled by exp(-nb)
        sc = math.exp(nb); etb = (etb-eb)*sc; e1 = -eb*sc
        s.d = np.concatenate([da, db, dg]); s.lv = np.concatenate([la, lb, lg]); s.n = np.concatenate([na, nbb-nb, ng]); s.eta = np.concatenate([ea+e1, etb, eg+etb[-1]])
        Vd = np.array([V(x)[0] for x in s.d]); K = np.exp(2*s.lv)/2; ro = K+Vd; H = np.sqrt(np.maximum(ro*(1-ro), 0)/3)*np.sign(s.d-s.phase); i = slice(len(da), len(da)+len(db)); H[i] = np.sin(cb)*np.cos(cb)/r3
        s.H, s.v = H, np.exp(s.lv); s.aH = np.exp(s.n)*H
    def lnF(s, C=249., edge=2., st=(0., 4.), kind=Q5, mode="F", dl=.0104):
        d, P = s.d, s.P; L = (1+dl)*s.L0/2*np.sin(s.w*d)**2; Lp = (1+dl)*s.L0/2*s.w*np.sin(2*s.w*d); r = (L/130)**16
        b = -2*L*(1+r)**(-1/16); bp = -2*Lp*(1+r)**(-1/16)/(1+r)
        if edge: S, Sp = step(-d, 0, edge); b, bp = b*S, bp*S-b*Sp
        lc = math.log(C); S, Sp = step(d, *st, kind)
        if mode == "F": F = C+(1-C)*S; l2, p2 = np.log(F), (1-C)*Sp/F
        else: l2, p2 = lc*(1-S), -lc*Sp
        return np.where(d <= 0, b+lc, l2), np.where(d <= 0, bp, p2)
    def g(s, lf): return s.aH+lf[1]*s.v*np.exp(s.n)/2
def modes(T, lf, ks, D=100., late=300., rtol=1e-9, full=False, stop=None):
    """n_k (and chi amplitude at stop)"""
    ga = T.g(lf); jac = np.exp(-T.n-T.lv); G = CubicSpline(T.d, ga*jac); E = CubicSpline(T.d, T.eta); E0 = E
    m = np.abs(ga); mm = np.maximum(m, np.abs(T.aH)); out = []
    post = np.maximum.accumulate(mm[::-1])[::-1]
    for k in np.atleast_1d(ks):
        if k >= D*mm.max(): D_ = .9*k/mm.max()*.5      # very large k: lower depth ratio, still far inside
        else: D_ = D
        i = max(int(np.argmax(k < D_*mm))-1, 0)
        if stop is None:
            ok = np.where((k > late*post) & (T.d > T.phase))[0]
            if not len(ok): raise ValueError("late end %g" % k)
            j = ok[0]
        else: j = int(np.searchsorted(T.d, stop))
        gp = np.gradient(ga[i:i+5], T.eta[i:i+5])[2] if i+5 < len(ga) else 0.
        e0 = float(T.eta[i]); t = -2j*k
        def f(d, y):
            e = 2*k*float(E(d)-e0); q = float(G(d)); z = complex(math.cos(e), math.sin(e)); return [q*y[1]*z, q*y[0]*z.conjugate()]
        r = solve_ivp(f, (T.d[i], T.d[j]), [1.+0j, ga[i]/t-gp/t**2], method="DOP853", rtol=rtol, atol=1e-13, max_step=.1)
        A, B = r.y[:, -1]; ph = 2*k*(T.eta[j]-e0); z = complex(math.cos(ph), math.sin(ph))
        if stop is None: out.append(abs(B-z.conjugate()*ga[j]/t)**2)
        else: out.append(abs(A+B*z)**2/(2*k)*math.exp(-2*T.n[j]-lf[0][j]))      # |chi_k|^2, overall phase dropped
    return np.array(out)
def charge(n, ks): return float(np.trapezoid(ks**4*n/2/math.pi**2, np.log(ks)))
KS = 10.**np.arange(-3, 1.5001, .05)
