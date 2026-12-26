"""chi modes from the hot era through the mass switch-off to the next bounce.

Canonical field u=sqrt(F) a^(3/2) chi. While m(phi) is large the mode is adiabatic and only its occupation changes:
  dn/dt = -g (n - n_BE(w)),  g=Gamma (local friction F Gamma chidot, literal action) or Gamma m/w (decay with time dilation).
The formal solution n=int n_BE d(exp(-I)), I(z)=int_0^z g dt, is a quadrature, so no stiff equation is solved.
When adiabaticity fails (z<<1 of the window) the exact linear equation is used; it acts on the state n: P=(1+2n) P_quench.
z = distance to the end of the window in units of its width, m=m0 S(z).
"""
from nlib import *
def shape(kind):
    """S(z) with full relative accuracy at small z"""
    if kind == "quintic": return lambda z: z**3*(10-15*z+6*z*z)
    if kind == "septic": return lambda z: z**4*(35-84*z+70*z*z-20*z**3)
    if kind == "cubic": return lambda z: z*z*(3-2*z)
    if kind == "smooth": return lambda z: 1/(1+np.exp(np.minimum(1/z-1/np.maximum(1-z, 1e-12), 700.)))
    raise ValueError(kind)
def friction(law, al, m0, m, T):
    x = np.maximum(m/(4*T), 1e-300)
    if law == "m": return al*m
    if law == "m3": return al*m*(m/m0)**2
    if law == "bose": return al*m/np.tanh(x)
    if law == "fermi": return al*m*np.tanh(x)
    if law == "m3bose": return al*m*(m/m0)**2/np.tanh(x)
    raise ValueError(law)
def occupation(k, m0, w, T, al, law="m", kind="quintic", local=True, npt=6000):
    """n(k) left at the end of the window; w=width/|dphi/dt|"""
    z = np.exp(np.linspace(math.log(1e-3 if kind == "smooth" else 1e-17), 0, npt)); m = m0*shape(kind)(z); om = np.hypot(m, k); g = friction(law, al, m0, m, T)
    if not local: g = g*m/om
    f = g*w*z; I = np.concatenate([[f[0]/4], f[0]/4+np.cumsum((f[1:]+f[:-1])/2*np.diff(np.log(z)))])
    e = np.exp(-np.minimum(I, 700.)); x = om/T; nb = np.where(x < 700, 1/np.expm1(np.minimum(x, 700.)), 0.)
    return float(nb[0]*(1-e[0])+np.sum((nb[1:]+nb[:-1])/2*(e[:-1]-e[1:])))
def quench(k, m0, w, kind="quintic", fr=0., start=900.):
    """heavy vacuum at z0, exact equation to z=0. Returns (u, udot) complex, normalised to <u u*>=|u|^2 for hbar=1; fr=3H+F'v/F"""
    Sh = shape(kind); lS = lambda z: float(np.log(Sh(np.float64(z))))
    if kind == "smooth": g = lambda l: lS(math.exp(l))+math.log(m0*w)-math.log(start)+2*l; lo = math.log(2e-3)
    else: g = lambda l: lS(math.exp(l))+math.log(m0*w)-math.log(start)+l; lo = math.log(1e-16)
    z0 = min(math.exp(brentq(g, lo, math.log(.6))) if g(math.log(.6)) > 0 else .6, .6)
    mm = math.hypot(m0*float(Sh(np.float64(z0))), k); h = 1e-6
    dm = -(m0*float(Sh(np.float64(z0*(1+h))))**2*m0-m0*float(Sh(np.float64(z0*(1-h))))**2*m0)/(2*h*z0*w)/2/mm    # d omega/dt
    y = [1., 0., (-dm/2/mm-fr/2)/mm, -1.]; c = w*z0
    def f(x, y):
        z = max(z0*(1-x), 1e-300); m2 = ((m0*float(Sh(np.float64(z))))**2 if z > 1.5e-3 or kind != "smooth" else 0.)+k*k
        return [c*mm*y[2], c*mm*y[3], -c*m2/mm*y[0]-c*fr*y[2], -c*m2/mm*y[1]-c*fr*y[3]]
    y = solve_ivp(f, (0, 1), y, method="DOP853", rtol=1e-10, atol=1e-13).y[:, -1]; s = 1/math.sqrt(2*mm)
    return complex(y[0], y[1])*s, complex(y[2], y[3])*s*mm
def quench_factor(k, m0, w, kind="quintic"):
    """1+2|beta|^2 of the switch-off for k well inside the horizon"""
    u, p = quench(k, m0, w, kind); return k*abs(u)**2+abs(p)**2/k
def transfer(U, I, o, rel, dl, k):
    """real linear map: chi(bounce)=M1 u+M2 p, u=sqrt(F)chi and p=sqrt(F)chidot at release, a=1 there; k physical at release"""
    n, p0, v = rel["n"], rel["p"], rel["v"]; l0 = U.lnF(p0, dl)[0]; t = o["turn"]; r = o["contr"]; mm = max(k, I["H0"])
    a3 = math.exp(3*n); x1 = U.X(U.G(p0)[0]*v*v/2+U.V(p0)[0]+o["R"]*math.exp(-4*n)+o["M"]/a3); c1 = math.sqrt(x1)
    def rate(Y, nn, l, c):
        e = math.exp(nn-n); F = math.exp(l-l0); A = c*mm/e**3/F; B = -c*k*k/mm*e*F
        return [A*Y[1], B*Y[0], A*Y[3], B*Y[2]]
    def g(s, Y): q, _, _, nn = t.sol(s); return rate(Y, nn, U.lnF(q, dl)[0], 1/c1)
    y = solve_ivp(g, (0, t.t[-1]), [1., 0., 0., 1.], method="LSODA" if k < 3*I["H0"] else "DOP853", rtol=1e-9, atol=1e-13).y[:, -1]
    def h(p, Y): lv, nn = r.sol(p); return rate(Y, nn, U.lnF(p, dl)[0], math.exp(-lv))
    y = solve_ivp(h, (r.t[0], r.t[-1]), y, method="LSODA", rtol=1e-9, atol=1e-13).y[:, -1]
    s = math.exp(-l0/2); return y[0]*s, y[2]*s/mm
K1 = 3.                      # below K1 H0 the exact phase is kept, above it the phase of the free wave is averaged (checked in n0_langevin.py)
class Point:
    """background plus everything that does not depend on the friction law or on the shape of the switch-off"""
    def __init__(s, U, I, dl=None, fitC=True, light=False):
        s.U, s.I = U, I; s.o = o = U.cyc(I["phase"], U.chi0, trace=True); s.rel = release(U, I, o); assert s.rel["full"], "window not finished in the late branch"
        s.sp = spectrum(U, I, o); s.dl = s.sp["delta"] if dl is None else dl; s.d = dN(U, I, names=("radiation",) if light else ("radiation", "matter", "today"))
        P = chi_power(U, I, o, s.sp["kp"], s.dl); s.As = s.d["N1"]**2*P; s.norm = AS/s.As if fitC else 1.   # power is proportional to 1/C
        s.H0 = H0 = I["H0"]; s.nb = o["n_end"]; s.n = s.rel["n"]; s.T = T_at(I, s.n); s.wq = abs(1/s.rel["v"]); s.kl = lambda l: k_ell(I, l)*math.exp(-s.n+s.nb)
        s.hb = hbar(I["Eb"]); s.fr = 3*s.rel["H"]+U.lnF(s.rel["p"], s.dl)[1]*s.rel["v"]
        s.klow = np.geomspace(1e-3, K1, 36)*H0; s.M = [transfer(U, I, o, s.rel, s.dl, k) for k in s.klow]
        s.khi = np.geomspace(K1*H0, s.kl(2500), 160); pre = lambda k: s.norm*s.hb*k**3/2/math.pi**2
        s.vlow = np.array([pre(k)*(a*a/2/k+b*b*k/2) for k, (a, b) in zip(s.klow, s.M)])
        g = np.array([K1, 7., 18., 45., 110.])*H0; q = [pre(k)*(a*a/2/k+b*b*k/2) for k, (a, b) in ((k, transfer(U, I, o, s.rel, s.dl, k)) for k in g)]
        g2 = np.geomspace(1500*H0, s.kl(2500), 40); q += [chi_power(U, I, o, k*math.exp(s.n-s.nb), s.dl)*s.norm for k in g2]; g = np.concatenate([g, g2])
        s.vac = lambda k: np.exp(np.interp(np.log(k), np.log(g), np.log(np.array(q))))
    def run(s, al=None, law="m", kind="quintic", Tf=1., local=True, m0=None, off=None, noT=False):
        U = s.U; al = U.al if al is None else al; m0 = U.m if m0 is None else m0; w = (U.off[1]-U.off[0])*s.wq; T = s.T*Tf
        nl = np.array([0. if noT else occupation(k, m0, w, T, al, law, kind, local) for k in s.klow]); nh = np.array([0. if noT else occupation(k, m0, w, T, al, law, kind, local) for k in s.khi])
        cache = s.__dict__.setdefault("qc", {})
        if (kind, m0) not in cache:
            Pq = []
            for k, (a, b) in zip(s.klow, s.M):
                u, p = quench(k, m0, w, kind, s.fr); Pq.append(s.norm*s.hb*k**3/2/math.pi**2*abs(a*u+b*p)**2)
            fh = []; one = False
            for k in s.khi:
                fh.append(1. if one else quench_factor(k, m0, w, kind)); one = one or abs(fh[-1]-1) < 1e-7
            cache[kind, m0] = Pq, fh
        Pq, fh = cache[kind, m0]
        Pq = np.array(Pq); fh = np.array(fh); vh = s.vac(s.khi); vl = s.vlow
        k = np.concatenate([s.klow, s.khi]); vac0 = np.concatenate([vl, vh]); vq = np.concatenate([Pq, vh*fh]); n = np.concatenate([nl, nh]); full = vq*(1+2*n)
        kh = s.rel["H"]; k2 = s.kl(2); x = np.log(k); tr = lambda P, a, b: float(np.trapezoid(np.where((k >= a) & (k <= b), P, 0.), x)); lo = k[0]
        c0 = U.chi0; r = {"n_long": float(n[0]), "rms_massless_vacuum": math.sqrt(tr(vac0, kh, k2))/c0, "rms_vacuum": math.sqrt(tr(vq, lo, k2))/c0, "rms_thermal": math.sqrt(tr(full-vq, lo, k2))/c0, "rms_total": math.sqrt(tr(full, lo, k2))/c0,
            "rms_from_k_below_H_release": math.sqrt(tr(full, lo, kh))/c0, "rms_k_above_3H0": math.sqrt(tr(full, K1*s.H0, k2))/c0}
        for l in (2, 3, 10, 100): r[f"factor_l{l}"] = float(1+2*(0. if noT else occupation(s.kl(l), m0, w, T, al, law, kind, local)))
        r["k_l2_over_T"] = k2/T; return r, dict(k_over_H0=(k/s.H0), massless=vac0, vacuum=vq, n=n, total=full)
