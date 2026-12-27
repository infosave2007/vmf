"""Own TreePM: driver, initial conditions, long-range mesh, snapshots. a=1 at the epoch where the largest top-hat rms of the linear spectrum is 1.686; EdS, H=a^-1.5, t=2/3 a^1.5; p=a^2 dx/dt.
argv of a run: name n(particles per side) npart_per_M1 point(0,1,2) seed a_end [key=value ...]"""
import os, sys, json, math, time, ctypes as ct
import numpy as np, scipy.fft as sf
from scipy.special import erfc
HERE = os.path.dirname(os.path.abspath(__file__)); WK = os.path.join(os.environ["UNI_SCRATCH"], "work_e_rem"); TH = int(os.environ.get("OMP_NUM_THREADS", "1"))
C = ct.CDLL(os.path.join(WK, os.environ.get('TPM', 'tpm.so'))); dp = ct.POINTER(ct.c_double); fp = ct.POINTER(ct.c_float); C.ninter.restype = ct.c_int64
for q, t in (("px", dp), ("pp", dp), ("pa", fp), ("pid", ct.POINTER(ct.c_int)), ("plv", ct.POINTER(ct.c_byte))): getattr(C, q).restype = t
D = lambda x: x.ctypes.data_as(dp); F = lambda x: x.ctypes.data_as(fp); c_d = ct.c_double
IK = lambda a, b: 2*(math.sqrt(b)-math.sqrt(a)); ID_ = lambda a, b: 2*(a**-.5-b**-.5); A_ = lambda t: (1.5*t)**(2/3); T_ = lambda a: a**1.5/1.5
W_ = lambda x: np.where(x < .02, 1-x*x/10, 3*(np.sin(x)-x*np.cos(x))/np.maximum(x, 1e-9)**3)
class Spec:
    """linear rms per ln k at a=1, k in units of ko; M in units of rho ko^-3"""
    def __init__(s, i=1, kind="model", n=1.):
        if kind == "model": o = json.load(open(os.path.join(HERE, "s1_spectrum.json")))[i]; s.k = np.array(o["k_over_ko"]); s.y = np.array(o["rms_per_lnk_scaled_to_first_collapse"]["0"]); s.o = o
        else: s.k = np.geomspace(1e-4, 1e4, 200); s.y = s.k**((n+3)/2)
        if kind == "model": lo = s.k < .02; s.y[lo] = s.y[~lo][0]*(s.k[lo]/s.k[~lo][0])**2                                 # deep k^2 tail: horizon effects outside the box range removed
        s.y = s.y+1e-12; g = np.geomspace(s.k[0], s.k[-1], 3000); s.g = g; s.yg = s.rms(g)
        if kind == "model": s.M = np.geomspace(1e-2, 1e9, 500); q = s.sig(s.M); s.norm = 1.686/q.max(); s.y *= s.norm; s.yg *= s.norm; q *= s.norm; s.S = q; s.M1 = s.M[np.where(q > .5*q.max())[0][-1]]
    def rms(s, k): return np.exp(np.interp(np.log(k), np.log(s.k), np.log(s.y)))
    def sig(s, M): R = (3*np.atleast_1d(M)/4/math.pi)**(1/3); return np.array([math.sqrt(np.trapezoid((s.yg*W_(r*s.g))**2, np.log(s.g))) for r in R])
class Sim:
    def __init__(s, x, p, a, eps, rsc=1.25, rcf=5.5, mesh=2, theta=.5, eta=.025, lna=.02, cpm=.3, phys=True, a_soft=1.):
        s.N = len(x); s.n = round(s.N**(1/3)); s.ng = mesh*s.n; s.a = a; s.t = T_(a); s.eps = eps; s.rs = rsc/s.ng; s.rc = rcf*s.rs; s.th = theta; s.eta = eta; s.lna = lna; s.cpm = cpm; s.phys = phys; s.as_ = a_soft
        z = np.cos(np.linspace(0, math.pi, 400)); u = (z+1)/2*rcf/2; f = erfc(u)+2*u/math.sqrt(math.pi)*np.exp(-u*u); c = np.polynomial.chebyshev.cheb2poly(np.polynomial.chebyshev.chebfit(z, f, 12)); s.fiterr = float(np.max(abs(np.polyval(c[::-1], z)-f)))
        x = np.ascontiguousarray(x, float); p = np.ascontiguousarray(p, float); i = np.arange(s.N, dtype=np.int32); C.init(s.N, D(x), D(p), i.ctypes.data_as(ct.POINTER(ct.c_int)), c_d(s.rs), c_d(s.rc), D(c), 12); C.build()
        k = sf.fftfreq(s.ng, 1/s.ng); kz = np.arange(s.ng//2+1); s.G = None; s.kk = (k, kz); s.first = True; s.log = []; s.nt = 0; s.ts = 0; s.tp = 0; s.wt = time.time(); s.pm()
        s.lev(0, 1e9)
    def e(s, a=None): a = a or s.a; return s.eps/max(a/s.as_, 1.) if s.phys else s.eps
    def arr(s): N = s.N; g = lambda f, m, t: np.ctypeslib.as_array(f(), shape=(N*m,)).reshape(N, m) if m > 1 else np.ctypeslib.as_array(f(), shape=(N,)); return g(C.px, 3, 0), g(C.pp, 3, 0), g(C.pid, 1, 0)
    def green(s):
        k, kz = s.kk; h = math.pi/s.ng; a = np.sinc(k/s.ng)**2; b = np.sinc(kz/s.ng)**2; ex = np.exp(-(2*math.pi*k*s.rs)**2)/a**2; ez = np.exp(-(2*math.pi*kz*s.rs)**2)/b**2; k2 = (2*math.pi)**2
        G = np.empty((s.ng, s.ng, s.ng//2+1), np.float32)
        for i in range(s.ng): q = k2*(k[i]**2+k[:, None]**2+kz[None, :]**2); q[q == 0] = np.inf; G[i] = -1.5*ex[i]*ex[:, None]*ez[None, :]/q
        return G
    def pm(s):
        t0 = time.time(); g = np.empty((s.ng,)*3, np.float32); C.deposit(F(g), s.ng); g *= s.ng**3/s.N; q = sf.rfftn(g, workers=TH, overwrite_x=True)
        if s.G is None: s.G = s.green()
        q *= s.G; s.phi = np.ascontiguousarray(sf.irfftn(q, s=g.shape, workers=TH, overwrite_x=True).astype(np.float32)); s.tp += time.time()-t0
    def lev(s, lmin, Dt): s.D = Dt; C.force(lmin, c_d(s.e()), c_d(s.th)); 
    def step(s, a_max):
        """one long step"""
        x, p, _ = s.arr(); v = math.sqrt(np.mean(p[::max(1, s.N//100000)]**2)*3)/s.a; H = s.a**-1.5; Dt = min(s.lna/H, s.cpm*s.rs*s.a/v); t1 = s.t+Dt; s.last = False
        if A_(t1) >= a_max*(1-1e-9): t1 = T_(a_max); Dt = t1-s.t; s.last = True
        elif A_(t1+.3*Dt) > a_max: t1 = (s.t+T_(a_max))/2; Dt = t1-s.t
        a0, a1 = s.a, A_(t1); am = A_(s.t+Dt/2); C.pmkick(F(s.phi), s.ng, c_d(IK(a0, am))); LM = 14
        c2 = lambda a: 2*s.eta*s.e(a)*a**3; dl = lambda l: Dt/2**l; C.build(); L = C.levels(0, c_d(Dt), c_d(c2(a0)), LM); t = 0; fin = 2**LM; tick = 0; nb = 0      # tick in units of Dt/2^LM
        def kk(l0, half0):                                       # half kicks of levels >= l0: half0 +1 opening from now, -1 closing up to now
            w = np.array([IK(A_(s.t+tick*Dt/fin), A_(s.t+tick*Dt/fin+dl(l)/2)) if half0 > 0 else IK(A_(s.t+tick*Dt/fin-dl(l)/2), A_(s.t+tick*Dt/fin)) for l in range(LM+1)]); C.kick(l0, D(w))
        kk(0, 1)
        while tick < fin:
            st = fin >> L; ta, tb = s.t+tick*Dt/fin, s.t+(tick+st)*Dt/fin; C.drift(c_d(ID_(A_(ta), A_(tb)))); tick += st; nb += 1; s.nt += 1; s.a = A_(tb)
            l0 = LM
            while l0 > 0 and tick % (fin >> (l0-1)) == 0: l0 -= 1             # levels >= l0 end a step now
            if nb % 4 == 0: C.build()
            else: C.do_refit()
            C.force(l0, c_d(s.e()), c_d(s.th)); kk(l0, -1)
            if tick < fin: L = C.levels(l0, c_d(Dt), c_d(c2(s.a)), LM); kk(l0, 1)
        s.t = t1; s.a = a1; s.pm(); C.pmkick(F(s.phi), s.ng, c_d(IK(am, a1))); s.ts += 1; return L
    def energy(s, st=1):
        x, p, _ = s.arr(); T = .5*np.sum(p**2)/s.N/s.a**2; o = np.zeros(2); C.build(); C.srpot(c_d(s.e()), c_d(.4), st, D(o)); q = np.zeros(1); C.pmpot(F(s.phi), s.ng, D(q)); wl = q[0]/s.N+1.5/s.N*0
        self_ = 1.5/(4*math.pi)/s.N/s.rs/math.sqrt(math.pi); back = 1.5*s.rs**2                 # self energy of the mesh part removed; uniform part: mean of the short-range pair potential is not subtracted by the tree
        return dict(a=s.a, T=T, W=(o[0]+wl+self_+back)/2/s.a, V=o[1]/2/s.a)
    def run(s, outs, cb, tmax=1e9, en=True):
        K = lambda: dict(a=s.a, T=.5*float(np.sum(s.arr()[1]**2))/s.N/s.a**2); big = s.N > 3e5; E = [s.energy()] if en else []
        for a in outs:
            while s.a < a*(1-1e-9):
                L = s.step(a)
                if en: E.append(s.energy() if s.last or (s.ts % 12 == 0 and not big) else K())
                if s.ts % 10 == 0: print("step %d a %.4f ln %.3f ticks %d L %d inter/part %.0f wall %.0f pm %.0f" % (s.ts, s.a, math.log(s.a), s.nt, L, C.ninter()/s.N, time.time()-s.wt, s.tp), flush=True)
                if time.time()-s.wt > tmax: cb(s, E); return E
            cb(s, E)
        return E
def ics(sp, n, L, a, seed, lpt2=True, nseed=None, plane=None):
    """grid start, Gaussian field with modes fixed by the seed for every n (phases drawn on nseed^3). L in units 1/ko. returns x, p"""
    ns = nseed or n; rng = np.random.default_rng(seed); w = sf.rfftn(rng.standard_normal((ns,)*3).astype(np.float32), workers=TH)/ns**1.5            # unit variance per mode
    if ns != n:                                              # cut to the smaller grid
        h = n//2; idx = np.r_[0:h, ns-h:ns]; w = w[np.ix_(idx, idx, np.arange(h+1))]; w[h] = 0; w[:, h] = 0; w[:, :, h] = 0
    k = sf.fftfreq(n, 1/n); kz = np.arange(n//2+1); KX, KY, KZ = np.meshgrid(k, k, kz, indexing="ij", sparse=True); q = np.sqrt(KX**2+KY**2+KZ**2); q[0, 0, 0] = 1; kp = 2*math.pi/L*q; amp = sp.rms(np.clip(kp, sp.k[0], sp.k[-1]))/np.sqrt(4*math.pi*q**3); amp[q >= n/2] = 0; amp[0, 0, 0] = 0      # var of delta per mode: Delta^2/(4 pi q^3)
    d = w*amp*n**3*a; ph = -d/(q*2*math.pi)**2; inv = lambda z: sf.irfftn(z, s=(n,)*3, workers=TH); K = [KX*2*math.pi, KY*2*math.pi, KZ*2*math.pi]                                  # displacement psi=-grad phi, laplace phi=delta
    s1 = [inv(-1j*k_*ph) for k_ in K]; s2 = [0, 0, 0]
    if lpt2:
        t = lambda i, j: inv(-K[i]*K[j]*ph); a_, b, c = t(0, 0), t(1, 1), t(2, 2); src = a_*b+a_*c+b*c-t(0, 1)**2-t(0, 2)**2-t(1, 2)**2; p2 = -sf.rfftn(src, workers=TH)/(q*2*math.pi)**2; p2[0, 0, 0] = 0; s2 = [inv(1j*k_*p2)*(-3/7) for k_ in K]
    g = (np.arange(n)+.5)/n; x = np.empty((n**3, 3)); p = np.empty_like(x)
    for i in range(3): sh = [1, 1, 1]; sh[i] = n; x[:, i] = (g.reshape(sh)+s1[i]+s2[i]).ravel(); p[:, i] = a**.5*(np.broadcast_to(s1[i], (n,)*3)+2*s2[i]).ravel()             # p=a^2 xdot, xdot=H f psi, H a^2=a^.5
    return x % 1., p
def box(sp, n, npm): return (n**3*sp.M1/npm)**(1/3)              # box side in 1/ko
if __name__ == "__main__":
    nm, n, npm, ip, seed, aend = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]); kw = dict(q.split("=") for q in sys.argv[7:]); sp = Spec(ip); L = float(kw.get("L", box(sp, n, npm))); npm = n**3*sp.M1/L**3; ai = float(kw.get("ai", .05)); R1 = (3*sp.M1/4/math.pi/178)**(1/3); eps = R1/L*float(kw.get("eps", 1/30))
    if "restart" in kw: z = np.load(os.path.join(WK, kw["restart"])); x, p, ai = z["x"].astype(float), z["p"].astype(float), float(z["a"])
    else: x, p = ics(sp, n, L, ai, seed, nseed=int(kw["nseed"]) if "nseed" in kw else None)
    S = Sim(x, p, ai, eps, eta=float(kw.get("eta", .025)), theta=float(kw.get("theta", .7)), cpm=float(kw.get("cpm", .3)), lna=float(kw.get("lna", .02))); del x, p
    meta = dict(name=nm, n=n, npm=npm, point=ip, seed=seed, L_ko=L, eps_box=eps, eps_over_R1=eps*L/R1, ai=ai, M1=sp.M1, R1_box=R1/L, fit=S.fiterr, args=sys.argv[1:]); print(meta, flush=True)
    def cb(s, E): x, p, i = s.arr(); o = np.argsort(i); fn = os.path.join(WK, "snap_%s_%.3f.npz" % (nm, math.log(s.a))); np.savez(fn, x=(x[o] % 1.).astype(np.float32), p=p[o].astype(np.float32), a=s.a); json.dump(dict(meta=meta, E=E, ticks=s.nt, steps=s.ts, wall=time.time()-s.wt), open(os.path.join(WK, "run_%s.json" % nm), "w")); print("snapshot", fn, flush=True)
    outs = [math.exp(z) for z in np.arange(-.5, 20, .25)]; outs = [z for z in outs if ai*1.01 < z < aend*.999]+[aend]; S.run(outs, cb, float(kw.get("tmax", 1e9)))
