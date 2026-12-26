"""Own code for the joint point of variant C: background, joint fit, quanta, noise. Written from the action; nothing imported from the earlier solvers.

Units M_Pl=1, density E_b^4. Law: rho=x+2 d0 xs(1-exp(-x/xs)), 3H^2=x(1-x). a=1 at the bounce.
Clocks: t with angle q (x=cos^2 q) at the bounce; N in the expansion; phi from the release of chi through the turnaround to the bounce and beyond.
"""
import os, sys, json, math
sys.dont_write_bytecode = True; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from math import exp, log, sin, cos, sqrt, pi
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__)); WORK = os.path.join(os.environ.get("UNI_SCRATCH", "/tmp"), "work_verify_c_joint")
MP = 2.435e18; H100 = 2.1332e-42; T0 = 2.34865e-13; PHF = 23.64604833/40; AS, NS = 2.1e-9, .965; R3 = sqrt(3)
FITS = {r["data"].replace("planck_desi", "pd")+("_d1" if r["delta0"] == 1 else "_d03"): r for r in json.load(open("/home/user/infosave2007/cuscuton-cycles/verification/data/v8_likelihood_fits.json"))["fits"] if r["model"] == "strong_screening"}
STEP = {"cubic": (lambda t: t*t*(3-2*t), lambda t: 6*t*(1-t)), "quintic": (lambda t: t**3*(10+t*(6*t-15)), lambda t: 30*(t*(1-t))**2), "septic": (lambda t: t**4*(35+t*(-84+t*(70-20*t))), lambda t: 140*(t*(1-t))**3)}
def st(z, a, b, k="quintic"):
    t = (z-a)/(b-a)
    return (0., 0.) if t <= 0 else (1., 0.) if t >= 1 else (STEP[k][0](t), STEP[k][1](t)/(b-a))
class Mod:
    def __init__(s, P=48., m=1e-13, al=1e-20, C=180., dl=.01, xs=0., d0=1., cde=1.4, VDE=0., R0=0., chi0=.5, edge=2., cst=(0., 4.), cmode="F", ckind="quintic", off=(31.5, 33.), offk="quintic", f=None, Eb=2.2e16):
        s.__dict__.update({k: v for k, v in locals().items() if k != "s"}); q = P/40; s.q = q; s.L0 = 1100*q*q; s.w = pi/P
        s.OFF, s.ON, s.AW, s.FW = [(a*q, b*q) for a, b in (off, (2, 6), (26, 31), (24, 31))]
    def V(s, p):
        e = s.Ve(p); g = 2*s.w*p; A = s.cde/2/s.w; z = s.VDE*exp(A*(sin(g)+.45*sin(2*g)+.18*sin(3*g)+.05*sin(4*g))); return e[0]+z, e[1]+z*s.cde*(cos(g)+.9*cos(2*g)+.54*cos(3*g)+.2*cos(4*g))
    def Ve(s, p):
        a = s.L0*sin(s.w*p)**2
        if a > 700: return 0., 0.
        e = -.25*exp(-a); return e, -e*s.L0*s.w*sin(2*s.w*p)
    def lnF(s, p):
        z = p % s.P
        if z <= s.FW[0]:
            g, gp = st(z, *s.cst, s.ckind)
            if g >= 1 or s.C == 1: return 0., 0.
            if s.cmode == "lnF": return log(s.C)*(1-g), -log(s.C)*gp
            v = s.C*(1-g)+g; return log(v), (1-s.C)*gp/v
        L = (1+s.dl)*s.L0/2*sin(s.w*z)**2; dL = (1+s.dl)*s.L0/2*s.w*sin(2*s.w*z); u = (L/130)**16; h = (1+u)**(-1/16); b, bp = -2*L*h, -2*dL*h/(1+u)
        g, gp = st(s.P-z, 0, s.edge); b, bp = b*g, bp*g-b*gp; a = b+log(s.C); r, rp = st(z, *s.FW); return r*a, r*bp+rp*a
    def mas(s, p):
        z = p % s.P; a, ap = st(z, *s.ON); b, bp = st(z, *s.OFF, s.offk); return s.m*a*(1-b), s.m*(ap*(1-b)-a*bp)
    def U(s, c): return (c*c/2, c) if s.f is None else (s.f**2*(1-cos(c/s.f)), s.f*sin(c/s.f))
    def x(s, r):
        if r <= 0: return 0.
        e = 2*s.d0*s.xs
        if s.xs == 0 or r > 700*s.xs+e: return r-e
        z, d = r/s.xs, 2*s.d0; y = max(z/(1+d), z-d)       # concave increasing function: Newton from the left is monotone
        for _ in range(60):
            h = (y-d*math.expm1(-y)-z)/(1+d*exp(-y)); y -= h
            if abs(h) <= 4e-16*y: break
        return y*s.xs
    def H(s, r): x = s.x(r); return sqrt(x*(1-x)/3)
    def scr(s, x): return 1+2*s.d0*(exp(-x/s.xs) if s.xs and x < 700*s.xs else 0.)
def expand(M, ph, chi, msw=400., rtol=1e-10):
    """bounce to the end of the decay: returns phi_freeze, R, Dust per unit (R=int (1-B)..., all decay products kept in one number D=int Gamma X dt e^{0} for matter and R for radiation)"""
    F = exp(M.lnF(ph)[0]); v0 = sqrt(2*(1+2*M.d0*M.xs-M.V(ph)[0]-M.R0))
    def rhs(H, p, v, c, w):
        V, Vp = M.V(p); l, lp = M.lnF(p); F = exp(l); m, mp = M.mas(p); U, Uc = M.U(c); return F, m, U, V, -3*H*v-Vp-F*(lp*m*m+2*m*mp)*U+lp*F*w*w/2, -(3*H+M.al*m+lp*v)*w-m*m*Uc
    def f(t, y):
        p, v, c, w, q, n = y; S, C = sin(q), cos(q); H = S*C/R3; F, m, U, V, a, b = rhs(H, p, v, c, w); return [v, a, w, b, R3/2*(v*v+F*w*w+4/3*M.R0*exp(-4*n))/M.scr(C*C), H]
    ev = lambda t, y: y[4]-1.1
    ev.terminal = True
    r = solve_ivp(f, (0, 50), [ph, v0, chi, 0., 0., 0.], method="DOP853", rtol=rtol, atol=1e-13, events=ev); p, v, c, w, q, n = r.y[:, -1]
    def rho(n, p, v, c, w): F, m, U, V, a, b = rhs(0., p, v, c, w); return v*v/2+F*w*w/2+V+F*m*m*U+M.R0*exp(-4*n)
    law = M.x(rho(n, p, v, c, w))/cos(q)**2-1
    def g(n, y):
        p, z, c, zc = y; e = exp(-3*n); v = z*e; F = exp(M.lnF(p)[0]); w = zc*e/F; H = M.H(rho(n, p, v, c, w)); F, m, U, V, a, b = rhs(0., p, v, c, w); lp = M.lnF(p)[1]
        return [v/H, a/e/H, w/H, F*(b+lp*v*w)/e/H]
    def ratio(n, y): e = exp(-3*n); v = y[1]*e; F = exp(M.lnF(y[0])[0]); return M.mas(y[0])[0]/M.H(rho(n, y[0], v, y[2], y[3]*e/F))-msw
    ratio.terminal = True
    F = exp(M.lnF(p)[0]); r = solve_ivp(g, (n, 80), [p, v*exp(3*n), c, F*w*exp(3*n)], method="LSODA", rtol=rtol, atol=1e-13, events=ratio, max_step=.2); n = r.t[-1]; p, z, c, zc = r.y[:, -1]; e = exp(-3*n); v = z*e; w = zc*e
    rr = rho(n, p, v, c, w); H = M.H(rr); mm = M.m; Hd = -(v*v+w*w+4/3*M.R0*exp(-4*n))/2; O2 = mm*mm-2.25*H*H-1.5*Hd
    X = exp(3*n)*((w+1.5*H*c)**2/2+mm*mm*M.U(c)[0]+(O2-mm*mm)*c*c/2)*mm/sqrt(O2); G = M.al*mm
    # averaged fluid; unknown phi, a^3 v, R, tau=int Gamma dt; dust made by the decay is a tiny share B and does not matter here
    def d(n, y):
        p, z, R, tau = y; V, Vp = M.V(p); e = exp(-3*n); H = M.H((z*e)**2/2+V+X*exp(-tau)*e+R*exp(-4*n)); return [z*e/H, -Vp/e/H, G*X*exp(-tau+n)/H, G/H]
    end = lambda n, y: y[3]-60.
    end.terminal = True
    r = solve_ivp(d, (n, 150), [p, z, M.R0, 0.], method="LSODA", rtol=rtol, atol=[1e-13, 1e-14, 1e-30, 1e-12], events=end, max_step=.25)
    # temperature history: radiation density when Gamma=H, and when Gamma t is large (for the check of item 4)
    return dict(phi=r.y[0, -1], R=r.y[2, -1], X=X, law=law, Nend=r.t[-1], n_osc=n, sol=r, G=G)
class Joint:
    """P from the freeze point, B from Omega_m, V_DE from H_0, C from A_s, delta from n_s, charge of the quanta from qtab"""
    def __init__(s, fit, m, al, qf, Q1, P=48.5, C=175., phase=1.3091, verbose=False, fast=None, **kw):
        s.chi0 = kw.get("chi0", .5); s.fit = fit; r = FITS[fit]; s.h = r["h"]; s.kw = kw; Eb = kw.get("Eb", 2.2e16); s.hb = (Eb/MP)**4; s.unit = Eb**2/MP; s.H0 = s.h*H100/s.unit; s.x0 = 3*s.H0**2; s.om = r["omega_m"]; s.orr = 4.18e-5/s.h**2
        s.base = dict(m=m, al=al, d0=r["delta0"], xs=r["x_s_over_x0"]*s.x0, cde=r["c_de"], **kw); s.dl, s.C, s.P, s.ph = .0095, C, P, phase; s.m, s.al = m, al
        for it in range(8):
            s.R0 = (qf(s.C)+2*Q1)*s.hb; s.fitP(); s.late(); s.after()
            if it == 0: s.dN()
            kp = .05/(s.h/2997.92458)*s.H0*exp(s.N0); s.kp = kp       # comoving, a=1 at the bounce that ends the cycle
            L = lambda d: (lambda M: [log(s.massless(k, M)) for k in (kp/math.e, kp, kp*math.e)])(s.mod(dl=d)); T = lambda d: (lambda q: 1+(q[2]-q[0])/2-NS)(L(d))
            a, b = s.dl, s.dl+.0008; fa, fb = T(a), T(b)
            for _ in range(8):
                c = b-fb*(b-a)/(fb-fa); a, fa, b = b, fb, c; fb = T(b)
                if abs(fb) < 1e-7: break
            s.dl = b; C2 = s.C*s.N1**2*s.massless(kp, s.mod())/AS; ch = abs(C2/s.C-1)+abs(s.phe-s.ph); s.C, s.ph = C2, s.phe
            if verbose: print(it, s.P, s.C, s.dl, s.ph, s.N1, flush=True)
            if ch < 3e-5: break
        s.dN()
    def mod(s, **k): return Mod(**{**s.base, "P": s.P, "C": s.C, "dl": s.dl, "R0": s.R0, "VDE": getattr(s, "VDE", 0.), **k})
    def fitP(s):
        f = lambda P: expand(Mod(**{**s.base, "P": P, "C": s.C, "R0": s.R0}), s.ph, s.chi0)["phi"]-PHF*P
        a = max(s.P+1.5, 50.) if not hasattr(s, "ex") else s.P+.05; fa = f(a); b = a+(fa if not hasattr(s, "ex") else -.05); 
        for _ in range(25):
            fb = f(b)
            if abs(fb) < 1e-9: break
            c = b-fb*(b-a)/(fb-fa); a, fa, b = b, fb, c
        s.slope = (fb-fa)/(b-a) if b != a else None; s.P = b; s.ex = expand(s.mod(), s.ph, s.chi0); s.resid = fb
    def late(s):
        R = s.ex["R"]; s.N0 = .25*log(R/(s.orr*s.x0)); s.Mt = s.om*s.x0*exp(3*s.N0); s.B = s.Mt/(s.ex["G"]*1) if 0 else None
        def g(l, full=False):
            M = s.mod(VDE=s.x0*exp(l))
            def f(n, y): V, Vp = M.V(y[0]); e = exp(-3*n); H = M.H((y[1]*e)**2/2+V+R*exp(-4*n)+s.Mt*e); return [y[1]*e/H, -Vp/e/H]
            r = solve_ivp(f, (s.N0-8, s.N0), [s.ex["phi"], 0.], method="LSODA", rtol=1e-10, atol=[1e-13, 1e-15], max_step=.1); y = r.y[:, -1]; e = exp(-3*s.N0); s.ptoday = y[0]; s.ytoday = y
            return M.H((y[1]*e)**2/2+M.V(y[0])[0]+R*exp(-4*s.N0)+s.Mt*e)/s.H0-1
        M1 = s.mod(VDE=1.); c = log((1-s.om+2*M1.d0*M1.xs/s.x0)/M1.V(s.ex["phi"])[0]); s.VDE = s.x0*exp(brentq(g, c-1, c+1.5, xtol=1e-11)); g(log(s.VDE/s.x0))
    def after(s):
        """today to the release, then with phi as the clock to the bounce and beyond"""
        M = s.mod(); R, D = s.ex["R"], s.Mt; rho = lambda n, K, V: K+V+R*exp(-4*n)+D*exp(-3*n)
        def G(p):
            z = p % M.P; a, ap = st(z, *M.AW)
            if ap == 0: return 1., 0.
            t = (z-M.AW[0])/(M.AW[1]-M.AW[0]); app = 60*t*(1-t)*(1-2*t)/(M.AW[1]-M.AW[0])**2; l, lp = M.lnF(p); F = exp(l)*s.chi0**2; return 1+F*ap*ap, F*(lp*ap*ap+2*ap*app)
        def f(n, y): e = exp(-3*n); g, gp = G(y[0]); v = y[1]*e/g; V, Vp = M.V(y[0]); H = M.H(rho(n, g*v*v/2, V)); return [v/H, (gp*v*v/2-Vp)/e/H]
        ev = lambda n, y: y[0]-M.OFF[1]
        ev.terminal = True
        y0 = s.ytoday; r = solve_ivp(f, (s.N0, s.N0+60), [y0[0], y0[1]], method="LSODA", rtol=1e-10, atol=[1e-13, 1e-15], max_step=.05, events=ev); assert r.status == 1, "no release"
        n, p, v = r.t[-1], r.y[0, -1], r.y[1, -1]*exp(-3*r.t[-1]); s.nr, s.pr, s.vr = n, p, v; x = M.x(rho(n, v*v/2, M.V(p)[0])); s.c0 = c0 = sqrt(x); s.Hr = M.H(rho(n, v*v/2, M.V(p)[0]))
        # y: ln v, asinh(c/c0), n ; c=cos q, H=c sqrt(1-c^2)/sqrt3
        def g(p, y):
            v = exp(y[0]); c = c0*math.sinh(y[1]); S = sqrt(1-c*c); ent = v*v+4/3*R*exp(-4*y[2])+D*exp(-3*y[2]); return [-(3*c*S/R3*v+M.V(p)[1])/v/v, -R3/2*S*ent/M.scr(c*c)/v/c0/math.cosh(y[1]), c*S/R3/v]
        e1 = lambda p, y: c0*math.sinh(y[1])+.5
        e1.terminal = True
        a = solve_ivp(g, (p, p+40), [log(v), math.asinh(1.), n], method="DOP853", rtol=1e-11, atol=1e-12, events=e1, max_step=.05, dense_output=True); p1 = a.t[-1]; v = exp(a.y[0, -1]); s.lawc = abs((v*v/2+M.V(p1)[0]+R*exp(-4*a.y[2, -1])+D*exp(-3*a.y[2, -1]))/.25-1)
        def b(p, y): v = exp(y[0]); return [-(3*sin(y[1])*cos(y[1])/R3*v+M.V(p)[1])/v/v, R3/2*v, sin(y[1])*cos(y[1])/R3/v]
        e2 = lambda p, y: y[1]-1.
        e2.terminal = True; e3 = lambda p, y: y[1]
        w = solve_ivp(b, (p1, p1+20), [a.y[0, -1], -math.acos(.5), a.y[2, -1]], method="DOP853", rtol=1e-11, atol=1e-13, events=[e2, e3], max_step=.02, dense_output=True); s.pb = w.t_events[1][0]; s.nb = float(w.sol(s.pb)[2]); s.phe = s.pb % M.P
        s.a, s.b, s.p1, s.p2 = a, w, p1, w.t[-1]; s.turn = float(np.interp(0, -a.y[1], a.t)); s.Tr = T0/s.unit/1.*exp(s.N0-n); s.Tr_H0 = T0/(s.h*H100)*exp(s.N0-n)
    def k2(s, l=2.): return l/14000./(s.h/2997.92458)*s.H0*exp(s.N0+s.nb-s.nr)      # physical at the release, for the next cycle
    def bg(s, p):
        """ln v, H, ln a (a=1 at the next bounce)"""
        if p <= s.p1: y = s.a.sol(p); c = s.c0*math.sinh(y[1]); return y[0], c*sqrt(1-c*c)/R3, y[2]-s.nb
        y = s.b.sol(p); return y[0], sin(y[1])*cos(y[1])/R3, y[2]-s.nb
    def massless(s, k, M, dep=200.):
        """k^3|chi|^2/2pi^2 at the bounce, k comoving with a=1 there; A,B amplitudes with the free phase taken out"""
        def z(p): lv, H, n = s.bg(p); l, lp = M.lnF(p); v = exp(lv); return lv, H, n, l, exp(n)*(H+lp*v/2)
        ps = np.linspace(max(s.turn+.05, s.pb-14*s.P/40), s.pb, 400); p0 = ps[0]
        for p in ps:
            _, H, n, _, g = z(p)
            if k < dep*max(abs(g), abs(H)*exp(n)): break
            p0 = p
        g0 = z(p0)[4]
        def f(p, y):
            lv, H, n, l, g = z(p); e = exp(-n-lv); c, d = cos(2*k*y[4]), sin(2*k*y[4]); q = g*e       # A'=g B e^{2ik eta}, B'=g A e^{-2ik eta}
            return [q*(y[2]*c-y[3]*d), q*(y[2]*d+y[3]*c), q*(y[0]*c+y[1]*d), q*(y[1]*c-y[0]*d), e]
        y = solve_ivp(f, (p0, s.pb), [1., 0., 0., g0/2/k, 0.], method="DOP853", rtol=1e-9, atol=1e-12).y[:, -1]; c, d = cos(2*k*y[4]), sin(2*k*y[4])
        u = complex(y[0], y[1])+complex(y[2], y[3])*complex(c, d); l = M.lnF(s.pb)[0]; return s.hb*k**3/2/pi**2*abs(u)**2/2/k*exp(-l)
    def slices(s, chi, Hs):
        e = expand(s.mod(), s.ph, chi, rtol=1e-11); M = s.Mt/s.ex["R"]**.75*e["R"]**.75       # both scale with X e^{-3N}: S=0 checked by dlnM
        lnM = log(e["X"]); N = brentq(lambda n: e["R"]*exp(-4*n)+0*M-Hs*Hs*3, s.N0-40, s.N0+5, xtol=1e-14); return N, e["phi"], e["R"], e["X"]
    def dN(s, h=.01):
        Hs = s.H0*sqrt(s.orr)*1e9**2; q = [s.slices(s.chi0*(1+j*h), Hs) for j in (-2, -1, 0, 1, 2)]; h *= s.chi0; D1 = lambda i, f=lambda z: z: (f(q[0][i])-8*f(q[1][i])+8*f(q[3][i])-f(q[4][i]))/12/h; D2 = (-q[0][0]+16*q[1][0]-30*q[2][0]+16*q[3][0]-q[4][0])/12/h/h
        s.N1 = D1(0); s.fNL = 5/6*D2/s.N1**2; s.r = -D1(1)/s.N1/2/sqrt(6); s.S = (D1(3, log)-.75*D1(2, log))/s.N1
    # ---- noise
    def transfer(s, ks):
        """chi at the bounce for (u=1,p=0) and (u=0,p=1) at the release, u=sqrt F chi, p=sqrt F chidot; k physical at the release, in H_0; vectorised over k"""
        M = s.mod(); l0 = M.lnF(s.pr)[0]; H0 = s.H0; n0 = s.nr-s.nb; ks = np.atleast_1d(ks); out = []
        for k in np.array_split(ks, max(1, len(ks)//25)):
            z = len(k)
            def f(p, y): lv, H, n = s.bg(p); e = n-n0; F = M.lnF(p)[0]-l0; a = H0*exp(-3*e-F-lv); b = -k*k*H0*exp(e+F-lv); y = y.reshape(4, z); return np.concatenate([a*y[1], b*y[0], a*y[3], b*y[2]])
            y = solve_ivp(f, (s.pr, s.pb), np.concatenate([np.ones(z), np.zeros(2*z), np.ones(z)]), method="DOP853", rtol=1e-8, atol=1e-11).y[:, -1].reshape(4, z); out.append(np.array([y[0], y[2]]).T*exp(-l0/2))
        return np.concatenate(out)
    def noise_setup(s, kmin=1e-3, K=30., dk=.08):
        """below K H_0 the exact phase is kept on a grid that resolves the oscillation in k; above K the massless spectrum times the averaged factor of the quench"""
        s.W = (s.mod().OFF[1]-s.mod().OFF[0])/s.vr*s.H0; s.m0 = s.m/s.H0; s.T = s.Tr_H0; s.k2T = s.k2()/s.H0/s.T; M = s.mod(); a0 = exp(s.nr-s.nb)
        s.kl = np.concatenate([np.geomspace(kmin, 1, 45), np.arange(1+dk, K, dk), [K]]); s.Mt2 = s.transfer(s.kl)
        g = np.concatenate([[K, 60., 120., 300., 1e3, 1e4], np.geomspace(1e6, s.k2()/s.H0, 16)]); s.kh = np.geomspace(K, s.k2()/s.H0, 300)
        P = [s.massless(k*s.H0*a0, M) for k in g]; s.Pg = (g, np.array(P)); s.Ph = np.exp(np.interp(np.log(s.kh), np.log(g), np.log(P)))
    def spread(s, law="m", kind="quintic", al=None, Tf=1., bath=True, parts=False):
        al = s.al if al is None else al; u2, v2, wn, fac = quench(kind, s.m0, s.W); pre = s.hb*s.H0**2/2/pi**2
        Pl = pre*s.kl**3*(s.Mt2[:, 0]**2*u2/wn+s.Mt2[:, 1]**2*v2*wn); P = np.concatenate([Pl, s.Ph*fac(s.kh/wn)]); k = np.concatenate([s.kl, s.kh])
        kk = np.geomspace(k[0], k[-1], 160); n = np.exp(np.interp(np.log(k), np.log(kk), np.log([occ(q, s.m0, s.W, s.T*Tf, al, law, kind)+1e-300 for q in kk]))) if bath and law != "closed" else 0*k; L = np.log(k); I = lambda y: sqrt(np.trapezoid(y, L))/s.chi0
        o = dict(vac=I(P), total=I(P*(1+2*n)), n0=float(n[0]), nl2=float(n[-1]), no_quench=I(np.concatenate([pre*s.kl**3*(s.Mt2[:, 0]**2/2/s.kl+s.Mt2[:, 1]**2*s.kl/2), s.Ph]))); return o
    def amax(s, law="m", kind="quintic", lim=.05):
        g = lambda q: log(s.spread(law, kind, al=10**q)["total"]/lim); return None if g(-30) > 0 else 10**brentq(g, -30, -12, xtol=.005)
LEAD = {"quintic": (10., 3), "septic": (35., 4), "cubic": (3., 2)}; QC = {}
def quench(kind, m0, W):
    """m=m0 c z^p near the end, s=wn t: u''+(s^2p+x^2)u=0 from the heavy vacuum at large s to s=0. Numerical; returns <u^2>,<v^2> at x=0, wn, and the factor of the averaged power for x=k/wn"""
    c, p = LEAD[kind]; wn = (c*m0/W**p)**(1/(p+1))
    if kind not in QC:
        def run(x):
            s0 = 1000.**(1/(p+1)); w = lambda s: sqrt(s**(2*p)+x*x); w0 = w(s0); dw = p*s0**(2*p-1)/w0       # time runs to smaller s: dw/dt=-dw/ds
            y = solve_ivp(lambda t, y: [y[2], y[3], -w(s0-t)**2*y[0], -w(s0-t)**2*y[1]], (0, s0), [1., 0., dw/2/w0, -w0], method="DOP853", rtol=1e-11, atol=1e-13).y[:, -1]/sqrt(2*w0); return y[0]**2+y[1]**2, y[2]**2+y[3]**2
        X = np.geomspace(1e-2, 40, 50); T = np.array([run(x) for x in X]); QC[kind] = (*run(0.), X, X*T[:, 0]+T[:, 1]/X)
    u, v, X, T = QC[kind]
    def fac(x): x = np.asarray(x); return np.where(x < X[0], x*u+v/np.maximum(x, 1e-300), np.where(x > X[-1], 1., np.interp(np.log(np.clip(x, X[0], X[-1])), np.log(X), T)))
    return u, v, wn, fac
GL = np.polynomial.legendre.leggauss(24)
def occ(k, m0, W, T, al, law="m", kind="quintic", panels=70):
    """dn/dt=-g(n-n_eq) in ln z, z distance to the end of the window; Gauss-Legendre panels; n=int g n_eq exp(-int_0^z g)"""
    e = np.linspace(-38, 0, panels+1); x = ((e[1:]+e[:-1])[:, None]+(e[1:]-e[:-1])[:, None]*GL[0])/2; h = (e[1]-e[0])/2; z = np.exp(x); S = np.maximum(STEP[kind][0](z), 0); m = m0*S
    g0 = {"m": al*m, "m3": al*m*S*S, "fermi": al*m*np.tanh(np.minimum(m/4/T, 50))}[law]*W*z; tot = (g0*GL[1]).sum(1)*h; J0 = np.concatenate([[0], np.cumsum(tot)[:-1]]); CM = cum(); J = J0[:, None]+h*g0@CM.T
    a = np.minimum(np.hypot(m, k)/T, 700); return float(((g0*np.exp(-np.minimum(J, 700))/np.expm1(a))*GL[1]).sum()*h)
_c = {}
def cum():
    if not _c:
        x, n = GL[0], len(GL[0]); V = np.polynomial.legendre.legvander(x, n-1); I = np.array([np.polynomial.legendre.legval(x, np.polynomial.legendre.legint(np.eye(n)[i], lbnd=-1)) for i in range(n)]).T; _c["m"] = I@np.linalg.inv(V)
    return _c["m"]
def gst(T): return 106.75 if T > 100 else 61.75 if T > .2 else 10.75
def Tdec(m, al, Eb=2.2e16, c=1.):
    """GeV, Gamma=c H"""
    G = al*m*Eb*Eb/MP/c; T = 1.
    for _ in range(40): T = sqrt(G*MP)*(pi**2*gst(T)/90)**-.25
    return T
def quanta(J, C, ks, tensor=False, dep=150., late=300., **kw):
    """occupation of canonical quanta made by contraction, bounce and the step of F, on the bounce of a solved cycle; first-order amplitudes, phi as the clock"""
    M = J.mod(C=C, VDE=0., **kw); y2 = J.b.y[:, -1]; p2 = J.p2
    g = lambda p, y: (lambda v, V: (lambda H: [-(3*H*v+V[1])/v/v, H/v])(M.H(v*v/2+V[0])))(exp(y[0]), M.Ve(p)); ext = solve_ivp(g, (p2, p2+26), [y2[0], y2[2]], method="DOP853", rtol=1e-11, atol=1e-13, max_step=.1, dense_output=True)
    def b(p):
        if p <= p2: return J.bg(p)
        lv, n = ext.sol(p); return lv, M.H(exp(2*lv)/2+M.Ve(p)[0]), n-J.nb
    def z(p): lv, H, n = b(p); lp = 0. if tensor else M.lnF(p)[1]; return lv, n, exp(n)*(H+lp*exp(lv)/2), exp(n)*H
    G = np.concatenate([np.linspace(J.pb-9*J.P/40, J.pb-1.5, 500), np.linspace(J.pb-1.5, J.pb+1.5, 1500)[1:], np.linspace(J.pb+1.5, p2+26, 900)[1:]]); Z = np.array([z(p) for p in G]); mx = np.maximum(abs(Z[:, 2]), abs(Z[:, 3])); aft = np.maximum.accumulate(mx[::-1])[::-1]; out = []
    for k in ks:
        i = max(int(np.argmax(k < min(dep, .6*k/mx.max()*2 if k > dep*mx.max() else dep)*mx))-1, 0); j = int(np.where((k > late*aft) & (G > J.pb))[0][0]); g0 = Z[i, 2]
        def f(p, y): lv, n, g, _ = z(p); e = exp(-n-lv); c, d = cos(2*k*y[4]), sin(2*k*y[4]); q = g*e; return [q*(y[2]*c-y[3]*d), q*(y[2]*d+y[3]*c), q*(y[0]*c+y[1]*d), q*(y[1]*c-y[0]*d), e]
        r = solve_ivp(f, (G[i], G[j]), [1., 0., 0., g0/2/k, 0.], method="DOP853", rtol=1e-9, atol=1e-13, max_step=.1).y[:, -1]
        g1 = Z[j, 2]; ph = complex(cos(2*k*r[4]), -sin(2*k*r[4])); B = complex(r[2], r[3])-ph*complex(0, g1/2/k)*complex(r[0], r[1]); out.append(abs(B)**2)
    return np.array(out)
def charge(ks, n): return float(np.trapezoid(ks**4*n/2/pi**2, np.log(ks)))
