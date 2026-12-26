"""Own background solver for the two-field cycle (no import from the builder or from the project).

x=cos(q)^2. Clocks: time with q near the bounce, N in the expansion, time with signed c=cos q near the turnaround,
phi itself in the contraction. M_Pl=1, rho_c=1.
"""
import math, os
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
MPL, PIV = 2.435e18, 0.05
FRZ = 23.64604833
FITS = "/home/user/infosave2007/cuscuton-cycles/verification/data/v8_likelihood_fits.json"

def smooth(kind):
    if kind == "cubic":
        return lambda t: t*t*(3-2*t), lambda t: 6*t*(1-t), lambda t: 6-12*t
    if kind == "septic":
        return (lambda t: t**4*(35-84*t+70*t*t-20*t**3), lambda t: 140*t**3*(1-t)**3, lambda t: 420*t*t*(1-t)**2*(1-2*t))
    return lambda t: t**3*(10-15*t+6*t*t), lambda t: 30*t*t*(1-t)**2, lambda t: 60*t*(1-t)*(1-2*t)

def ramp(z, a, b, s):
    """value, first and second derivative of a step from 0 at a to 1 at b"""
    t = (z-a)/(b-a)
    if t <= 0: return 0., 0., 0.
    if t >= 1: return 1., 0., 0.
    return s[0](t), s[1](t)/(b-a), s[2](t)/(b-a)**2

class Uni:
    def __init__(s, P=40., Ve=.25, VDE=1e-111, cde=1.3, xs=0., d0=1., chi0=.5, m=7.3e-11, al=1e-6, B=3.5e-18, C=1., f=None, R0=0.,
                 on=(2., 6.), off=(31.5, 33.), Aw=(26., 31.), Fw=(24., 31.), kind="quintic", Aend=None, msw=200., rtol=1e-11):
        s.__dict__.update({k: v for k, v in locals().items() if k != "s"})
        q = P/40; s.q = q; s.on, s.off, s.Aw, s.Fw = (tuple(z*q for z in w) for w in (on, off, Aw, Fw))
        s.S = smooth(kind); s.L0 = 1100*q*q; s.w = math.pi/P; s.Aend = chi0 if Aend is None else Aend
    # potential and functions of phi
    def V(s, p):
        a = s.L0*math.sin(s.w*p)**2; t = dt = 0.
        if a < 720: t = -s.Ve*math.exp(-a); dt = -t*s.L0*s.w*math.sin(2*s.w*p)
        k = 2*s.w; c = (1, .45, .18, .05); A = s.cde/k
        g = sum(z*math.sin((i+1)*k*p) for i, z in enumerate(c)); h = sum(z*(i+1)*k*math.cos((i+1)*k*p) for i, z in enumerate(c))
        e = s.VDE*math.exp(A*g); return t+e, dt+A*h*e
    def lnF(s, p, dl=0.):
        z = p % s.P
        if z <= s.Fw[0]:
            if s.C == 1 or z >= 4*s.q: return 0., 0.
            r = ramp(z, 0, 4*s.q, s.S); v = s.C+(1-s.C)*r[0]; return math.log(v), (1-s.C)*r[1]/v
        L = (1+dl)*s.L0/2*math.sin(s.w*z)**2; Lp = (1+dl)*s.L0/2*s.w*math.sin(2*s.w*z)
        u = (L/130)**16; g = (1+u)**(-1/16); a, b = -2*L*g+math.log(s.C), -2*Lp*g/(1+u); r = ramp(z, *s.Fw, s.S)
        return r[0]*a, r[0]*b+r[1]*a
    def mass(s, p):
        z = p % s.P; a = ramp(z, *s.on, s.S); b = ramp(z, *s.off, s.S); return s.m*a[0]*(1-b[0]), s.m*(a[1]*(1-b[0])-a[0]*b[1])
    def u(s, c):
        return (c*c/2, c) if s.f is None else (s.f**2*(1-math.cos(c/s.f)), s.f*math.sin(c/s.f))
    def G(s, p):
        """kinetic factor of phi when chi follows A(phi)"""
        r = ramp(p % s.P, *s.Aw, s.S); l, lp = s.lnF(p); F = math.exp(l); A1, A2 = s.Aend*r[1], s.Aend*r[2]
        return 1+F*A1*A1, F*lp*A1*A1+2*F*A1*A2
    # cuscuton law
    def X(s, rho):
        if rho <= 0: return 0.
        if s.xs == 0 or rho > 800*s.xs: return rho-2*s.d0*s.xs
        z = rho/s.xs; y = z/(1+2*s.d0) if z < 1 else max(z-2*s.d0, z/(1+2*s.d0))
        for _ in range(100):
            d = (y-2*s.d0*math.expm1(-y)-z)/(1+2*s.d0*math.exp(-y)); y -= d
            if abs(d) < 3e-16*y+1e-300: break
        return y*s.xs
    def H(s, rho):
        x = s.X(rho); return math.sqrt(x*(1-x)/3) if x > 0 else 0.
    def qd(s, x, ent):
        return math.sqrt(3)/2*ent/(1+2*s.d0*(math.exp(-x/s.xs) if s.xs and x < 700*s.xs else 0.))
    # resolved chi: derivatives in cosmic time of phi, v, chi, w
    def eqs(s, H, p, v, c, w):
        V, Vp = s.V(p); l, lp = s.lnF(p); F = math.exp(l); m, mp = s.mass(p); U, Uc = s.u(c); g = s.al*m
        Wp = F*(lp*m*m+2*m*mp)*U
        return V+F*m*m*U, F, g, m, -3*H*v-Vp-Wp+lp*F*w*w/2, -(3*H+g+lp*v)*w-m*m*Uc
    def out_of_bounce(s, phi, chi, w=0., R=0., M=0., qend=1.2):
        F = math.exp(s.lnF(phi)[0]); m = s.mass(phi)[0]
        v = math.sqrt(2*(1+2*s.d0*s.xs-s.V(phi)[0]-F*m*m*s.u(chi)[0]-R-M)-F*w*w)
        def f(t, y):
            p, v, c, w, q, n, R, M = y; C, S = math.cos(q), math.sin(q); H = S*C/math.sqrt(3)
            _, F, g, m, vd, wd = s.eqs(H, p, v, c, w); h = F*g*w*w
            ent = v*v+F*w*w+4/3*R*math.exp(-4*n)+M*math.exp(-3*n)
            return [v, vd, w, wd, s.qd(C*C, ent), H, (1-s.B)*h*math.exp(4*n), s.B*h*math.exp(3*n)]
        e = lambda t, y: y[4]-qend
        e.terminal = True
        r = solve_ivp(f, (0, 100), [phi, v, chi, w, 0, 0, R, M], method="LSODA", rtol=s.rtol, atol=[1e-13]*6+[1e-30, 1e-45], events=e, max_step=.05)
        return r.y_events[0][0], r
    def cyc(s, phi, chi, R=0., M=0., w=0., stopH=None, full=False, trace=False, nofluid=False):
        """one cycle; chi is evolved until it has decayed, then it sits in the minimum A(phi)"""
        R += s.R0; o = {}
        y, _ = s.out_of_bounce(phi, chi, w, R, M); p, v, c, w, q, n, R, M = y
        a3 = math.exp(3*n); F = math.exp(s.lnF(p)[0]); y = [p, v*a3, c, F*w*a3, R, M]
        rho = v*v/2+F*w*w/2+s.eqs(0, p, v, c, w)[0]+R*math.exp(-4*n)+M/a3; o["law_residual_bounce_exit"] = s.X(rho)/math.cos(q)**2-1
        def st(n, y):
            a3 = math.exp(3*n); v = y[1]/a3; F = math.exp(s.lnF(y[0])[0]); w = y[3]/a3/F; W, F, g, m, vd, wd = s.eqs(0., y[0], v, y[2], w)
            rho = v*v/2+F*w*w/2+W+y[4]*math.exp(-4*n)+y[5]/a3; return a3, v, w, W, F, g, m, vd, wd, rho, s.H(rho)
        def f(n, y):
            a3, v, w, W, F, g, m, vd, wd, rho, H = st(n, y); lp = s.lnF(y[0])[1]; h = F*g*w*w
            return [v/H, a3*vd/H, w/H, a3*F*(wd+lp*v*w)/H, (1-s.B)*h*a3*math.exp(n)/H, s.B*h*a3/H]
        e = lambda n, y: math.log(max(st(n, y)[6], 1e-300)/st(n, y)[10]/(1e99 if nofluid else s.msw))
        e.terminal, e.direction = True, 1
        gone = lambda n, y: (lambda z: math.log((z[9]-0)/max(z[4]*z[2]**2/2+z[4]*z[6]**2*s.u(y[2])[0], 1e-300)))(st(n, y))-math.log(1e12)
        gone.terminal, gone.direction = True, 1
        ev = [e]+([gone] if nofluid else [])
        r = solve_ivp(f, (n, 60), y, method="DOP853" if nofluid else "LSODA", rtol=s.rtol, atol=[1e-13]*4+[1e-30, 1e-45], events=ev, max_step=.1, dense_output=trace)
        o["field"] = r; n, y = r.t[-1], r.y[:, -1]
        a3, v, w, W, F, g, m, _, _, rho, H = st(n, y)
        o["n_switch"] = n
        if nofluid: Xc = 0.
        else:
            # adiabatic invariant of u=a^(3/2) chi with frequency^2=m^2-(9/4)H^2-(3/2)Hdot (anharmonic part kept in W)
            Hd = -.5*(v*v+w*w+4/3*y[4]*math.exp(-4*n)+y[5]/a3); Om2 = m*m-2.25*H*H-1.5*Hd
            Xc = a3*((w+1.5*H*y[2])**2/2+W+(Om2-m*m)*y[2]**2/2)*m/math.sqrt(Om2)
        z = [y[0], y[1], y[4], y[5], 0.]; X0 = Xc
        def ff(n, z):
            a3 = math.exp(3*n); v = z[1]/a3; V, Vp = s.V(z[0]); X = X0*math.exp(-z[4]); g = s.al*s.m
            H = s.H(v*v/2+V+(X+z[3])/a3+z[2]*math.exp(-4*n)); return [v/H, -a3*Vp/H, (1-s.B)*g*X*math.exp(n)/H, s.B*g*X/H, g/H]
        Hf = lambda n, z: s.H((z[1]*math.exp(-3*n))**2/2+s.V(z[0])[0]+(X0*math.exp(-z[4])+z[3])*math.exp(-3*n)+z[2]*math.exp(-4*n))
        if X0 > 0:
            e1 = lambda n, z: z[4]-70
            ev = [e1]
            if stopH: ev.append(lambda n, z: Hf(n, z)/stopH-1); ev[1].terminal = True
            e1.terminal = True
            r = solve_ivp(ff, (n, 100), z, method="LSODA", rtol=s.rtol, atol=[1e-13, 1e-13, 1e-30, 1e-45, 1e-11], events=ev, max_step=.1, dense_output=trace)
            o["fluid"] = r; o["X0"] = X0; n, z = r.t[-1], r.y[:, -1]
            if stopH and len(r.t_events[1]): o["N"] = r.t_events[1][0]; return o
        o.update(phi_freeze=z[0], R=z[2], M=z[3]); R, M = z[2], z[3]
        def lv(n, y):
            a3 = math.exp(3*n); G, Gp = s.G(y[0]); v = y[1]/a3/G; V, Vp = s.V(y[0]); K = G*v*v/2
            return a3, G, Gp, v, V, Vp, K, K+V+R*math.exp(-4*n)+M/a3
        def fl(n, y):
            a3, G, Gp, v, V, Vp, K, rho = lv(n, y); H = max(s.H(rho), 1e-4*math.sqrt(K+abs(V)))
            return [v/H, a3*(Gp*v*v/2-Vp)/H]
        e2 = lambda n, y: y[0]-(s.off[1]) if y[0] % s.P < s.P-3 else 1.
        e3 = lambda n, y: lv(n, y)[7]-.05*(lv(n, y)[6]+abs(lv(n, y)[4]))
        trap = lambda n, y: y[1]
        ev = [e2, e3, trap]
        if stopH: ev.append(lambda n, y: s.H(lv(n, y)[7])/stopH-1)
        for q in ev: q.terminal = True
        trap.direction = -1; e3.direction = -1
        r = solve_ivp(fl, (n, 250), [z[0], z[1]], method="LSODA", rtol=s.rtol, atol=[1e-13, 1e-14], events=ev, max_step=.1, dense_output=trace)
        o["late"] = r
        if stopH:
            o["N"] = r.t_events[3][0] if len(r.t_events[3]) else None; o["phi_stop"] = r.y[0, -1]; return o
        if len(r.t_events[2]): o["trap"] = True; return o
        n, y = r.t[-1], r.y[:, -1]; a3, G, Gp, v, V, Vp, K, rho = lv(n, y); H1 = s.H(rho); o["phi_rel"] = y[0]
        # turnaround with signed c; unit of c: c1
        x = s.X(rho); c1 = math.sqrt(x)
        def ft(t, y):
            p, v, c, n = y; G, Gp = s.G(p); V, Vp = s.V(p); vv = v*c1; cc = c*c1; H = cc*math.sqrt(1-cc*cc)/math.sqrt(3)
            ent = G*vv*vv+4/3*R*math.exp(-4*n)+M*math.exp(-3*n)
            return [vv/c1, (-3*H*vv-(Vp+Gp*vv*vv/2)/G)/c1/c1, -math.sqrt(1-cc*cc)*s.qd(cc*cc, ent)/c1/c1, H/c1]
        e4 = lambda t, y: y[2]+1.
        e4.terminal = True
        r = solve_ivp(ft, (0, 1e4), [y[0], v/c1, 1., n], method="LSODA", rtol=s.rtol, atol=1e-13, events=e4, max_step=.05, dense_output=trace); o["turn"] = r
        p, v, c, n = r.y[:, -1]; v *= c1; cc = c*c1; G = s.G(p)[0]
        rho = G*v*v/2+s.V(p)[0]+R*math.exp(-4*n)+M*math.exp(-3*n); o["law_residual_turnaround"] = s.X(rho)/cc**2-1
        i = int(np.argmin(abs(r.y[2]))); o["phi_turn"], o["n_turn"] = r.y[0, i], r.y[3, i]
        # contraction, clock phi; unknown ln v, n
        def fc(p, y):
            v = math.exp(y[0]); V, Vp = s.V(p); G, Gp = s.G(p); H = -s.H(G*v*v/2+V+R*math.exp(-4*y[1])+M*math.exp(-3*y[1]))
            return [(-3*H*v-(Vp+Gp*v*v/2)/G)/v/v, H/v]
        e5 = lambda p, y: math.exp(2*y[0])/2+s.V(p)[0]-math.cos(1.2)**2
        e5.terminal = True
        r = solve_ivp(fc, (p, p+80), [math.log(v), n], method="LSODA", rtol=s.rtol, atol=1e-13, events=e5, max_step=.01, dense_output=True); o["contr"] = r
        p, v, n = r.t[-1], math.exp(r.y[0, -1]), r.y[1, -1]
        # to the bounce: q from -1.2 to 0
        rho = v*v/2+s.V(p)[0]; q = -math.acos(math.sqrt(s.X(rho)))
        fb = lambda t, y: [y[1], -math.sqrt(3)*math.sin(y[2])*math.cos(y[2])*y[1]-s.V(y[0])[1], s.qd(math.cos(y[2])**2, y[1]**2), math.sin(y[2])*math.cos(y[2])/math.sqrt(3)]
        e6 = lambda t, y: y[2]
        e6.terminal = True
        r = solve_ivp(fb, (0, 100), [p, v, q, n], method="LSODA", rtol=s.rtol, atol=1e-13, events=e6, max_step=.02, dense_output=True); o["last"] = r
        p, v, _, n = r.y[:, -1]
        o.update(phi_end=p % s.P, n_end=n, law_residual_bounce=(v*v/2+s.V(p)[0])/(1+2*s.d0*s.xs)-1, R_end=R*math.exp(-4*n), M_end=M*math.exp(-3*n))
        return o

def fits():
    import json
    out = {}
    for r in json.load(open(FITS))["fits"]:
        if r["model"] == "strong_screening":
            out[r["data"].replace("planck_desi", "pd")+("_d1" if r["delta0"] == 1 else "_d03")] = r
    return out
def X0(h, Eb): return 3*(h/2997.92458/1.563738e38)**2*MPL**2/Eb**4

def tune(st, Eb=2.2e16, phase=1.309018009, fitm=True, late=True, **kw):
    """m from the freeze point, B from Omega_m/Omega_r^(3/4), VDE from H0: all by root finding on this solver"""
    x0 = X0(st["h"], Eb); H0 = math.sqrt(x0*(1-x0)/3); orr = 4.18e-5/st["h"]**2; om = st["omega_m"]
    base = dict(cde=st["c_de"], d0=st["delta0"], xs=st["x_s_over_x0"]*x0, VDE=1e-3*x0); base.update(kw)
    m = base.pop("m", 7.3e-11); chi0 = base["chi0"]
    fr = lambda lm: Uni(**{**base, "m": math.exp(lm)}).cyc(phase, chi0, stopH=1e4*H0)["phi_freeze"]-FRZ*base.get("P", 40.)/40
    if fitm:
        a = math.log(m); b = a+.05; fa, fb = fr(a), fr(b)
        for _ in range(30):
            if abs(fb) < 1e-9: break
            n = b-max(-.7, min(.7, fb*(b-a)/(fb-fa))); a, fa, b = b, fb, n; fb = fr(b)
        m = math.exp(b)
    base["m"] = m
    U = Uni(**base); r = U.cyc(phase, chi0, stopH=1e4*H0); base["B"] = U.B*(om*x0/(orr*x0)**.75)/(r["M"]/r["R"]**.75)
    U = Uni(**base); r = U.cyc(phase, chi0, stopH=1e4*H0)
    N0 = .25*math.log(r["R"]/(orr*x0)); z = r["phi_freeze"]
    # late root: H(N0)=H0
    def g(lv, keep=False):
        u = Uni(**{**base, "VDE": x0*math.exp(lv)}); R, M = r["R"], r["M"]
        def f(n, y):
            V, Vp = u.V(y[0]); a3 = math.exp(3*n); G, Gp = u.G(y[0]); v = y[1]/a3/G; H = u.H(G*v*v/2+V+R*math.exp(-4*n)+M/a3); return [v/H, a3*(Gp*v*v/2-Vp)/H]
        q = solve_ivp(f, (N0-9, N0), [z, 0.], method="LSODA", rtol=1e-11, atol=[1e-13, 1e-14], max_step=.1); y = q.y[:, -1]
        G = u.G(y[0])[0]; return u.H((y[1]*math.exp(-3*N0))**2/G/2+u.V(y[0])[0]+R*math.exp(-4*N0)+M*math.exp(-3*N0))/H0-1
    c = math.log((1-om+2*st["delta0"]*st["x_s_over_x0"])/(Uni(**{**base, "VDE": 1.}).V(z)[0]))
    base["VDE"] = x0*math.exp(brentq(g, c-1.5, c+1.5, xtol=1e-11))
    return Uni(**base), dict(x0=x0, H0=H0, orr=orr, om=om, h=st["h"], N0=N0, phase=phase, base=base, Eb=Eb)
