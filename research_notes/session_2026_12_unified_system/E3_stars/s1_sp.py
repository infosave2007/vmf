"""3D Schroedinger-Poisson, G=m=hbar=1: i psi_t = -lap psi/2 + U psi, lap U = 4 pi (|psi|^2 - mean). Split step, periodic box; optional absorbing layer near the edge.
Star mass from the central density: rho0=lam^4/(4 pi), M=2.0618 lam (profile of D3 d3_halos.sp); second estimate from the mass inside the half-density radius (0.2364 of the star).
Modes: box M L N seed tmax | halo M R N L seed tmax | merge ... ; writes a time series to E3_WORK and nothing else."""
import os, sys, json, math, time, numpy as np, numba as nb, pyfftw
W = os.environ["E3_WORK"]; MU, HALF = 2.0618, .2364; GAM = .0542
@nb.njit(fastmath=True)
def kick(psi, U, dt):
    a, b = psi.ravel(), U.ravel()
    for i in range(a.size): p = -dt*b[i]; a[i] *= complex(math.cos(p), math.sin(p))
@nb.njit(fastmath=True)
def dens(psi, rho, n0):
    a, b = psi.ravel(), rho.ravel(); s = 0.; mx = 0.; im = 0
    for i in range(a.size):
        d = a[i].real**2+a[i].imag**2; s += d; b[i] = d-n0
        if d > mx: mx = d; im = i
    return s, mx, im
@nb.njit(fastmath=True)
def maskmul(psi, w):
    a, b = psi.ravel(), w.ravel(); s = 0.
    for i in range(a.size):
        if b[i] < 1: d = a[i].real**2+a[i].imag**2; s += d*(1-b[i]*b[i]); a[i] *= b[i]
    return s
@nb.njit(fastmath=True)
def mul(a, b):
    x, y = a.ravel(), b.ravel()
    for i in range(x.size): x[i] *= y[i]
class SP:
    def __init__(s, n, L, dt, absorb=None):
        s.n, s.L, s.dt, s.dx = n, L, dt, L/n; k = 2*math.pi*np.fft.fftfreq(n, L/n); s.k2 = (k[:, None, None]**2+k[None, :, None]**2+k[None, None, :]**2); kr = 2*math.pi*np.fft.rfftfreq(n, L/n); k2r = k[:, None, None]**2+k[None, :, None]**2+kr[None, None, :]**2; k2r[0, 0, 0] = 1; g = -4*math.pi/k2r/n**3; g[0, 0, 0] = 0; s.gr = g.astype(np.float32)
        s.psi = pyfftw.empty_aligned((n, n, n), "complex64"); s.rho = pyfftw.empty_aligned((n, n, n), "float32"); s.rk = pyfftw.empty_aligned((n, n, n//2+1), "complex64"); th = int(os.environ.get("OMP_NUM_THREADS", "1")); f = ("FFTW_MEASURE",)
        s.F = pyfftw.FFTW(s.psi, s.psi, axes=(0, 1, 2), threads=th, flags=f); s.B = pyfftw.FFTW(s.psi, s.psi, axes=(0, 1, 2), direction="FFTW_BACKWARD", threads=th, flags=f, normalise_idft=False); s.RF = pyfftw.FFTW(s.rho, s.rk, axes=(0, 1, 2), threads=th, flags=f); s.RB = pyfftw.FFTW(s.rk, s.rho, axes=(0, 1, 2), direction="FFTW_BACKWARD", threads=th, flags=f, normalise_idft=False)
        s.pr = (np.exp(-.5j*s.k2*dt)/n**3).astype(np.complex64); x = (np.arange(n)-n/2)*L/n; s.r = np.sqrt(x[:, None, None]**2+x[None, :, None]**2+x[None, None, :]**2).astype(np.float32); s.mask = None; s.t = 0.
        if absorb: r0 = absorb*L/2; z = np.clip((s.r-r0)/(L/2-r0), 0, 1); s.mask = np.exp(-dt*2.*z**2).astype(np.float32); s.on = True
    def pot(s): m = dens(s.psi, s.rho, s.n0); s.RF.execute(); mul(s.rk, s.gr); s.RB.execute(); return m
    def step(s):
        s.F.execute(); mul(s.psi, s.pr); s.B.execute()              # drift dt
        q = s.pot(); kick(s.psi, s.rho, s.dt)
        if s.want is None: s.want = q[0]
        if abs(q[0]/s.want-1) > 3e-6: s.psi *= math.sqrt(s.want/q[0])          # single precision loses norm at 2e-7 per step; the exact flow keeps it, the absorbed part is counted
        if s.mask is not None: s.want -= maskmul(s.psi, s.mask)
        s.t += s.dt; return q
    def start(s): s.n0 = float((np.abs(s.psi)**2).mean()) if s.mask is None else 0.; s.want = None
    def energy(s):
        """total mass, kinetic, potential energy (density minus mean in the box)"""
        m, _, _ = s.pot(); U = s.rho.copy(); d = np.abs(s.psi)**2; V = .5*float((U.astype(np.float64)*d).sum())*s.dx**3; p = s.psi.copy(); s.F.execute(); K = .5*float((s.k2*np.abs(s.psi).astype(np.float64)**2).sum())/s.n**3*s.dx**3; s.psi[:] = p; return m*s.dx**3, K, V
    def star(s):
        d = np.abs(s.psi)**2; i = np.unravel_index(np.argmax(d), d.shape); d = np.roll(d, [s.n//2-j for j in i], (0, 1, 2)); o = np.argsort(s.r.ravel()[(h := s.r.ravel() < s.L/3)]); r = s.r.ravel()[h][o]; q = d.ravel()[h][o]; c = np.cumsum(q)*s.dx**3; b = np.arange(0, r[-1], s.dx); w = np.digitize(r, b); pr = np.bincount(w, q)[1:]/np.maximum(np.bincount(w)[1:], 1); j = np.argmax(pr < .5*pr[0]); rh = np.interp(.5*pr[0], [pr[j], pr[j-1]], [b[j]+s.dx/2, b[j-1]+s.dx/2]) if j else 0; return d.max(), float(np.interp(rh, r, c))/HALF, rh
def gauss_field(s, M, seed, env=None, v=1.):
    g = np.random.default_rng(seed); k2 = s.k2/v**2; a = np.exp(-k2/2)*np.exp(2j*math.pi*g.random(k2.shape)); s.psi[:] = a.astype(np.complex64); s.B.execute()
    if env is not None: s.psi *= env
    s.psi *= math.sqrt(M/float((np.abs(s.psi)**2).sum()*s.dx**3))
def run(s, tmax, name, meta, every=20, big=2000, wall=1e9):
    s.start(); e0 = s.energy(); T, X, S = [], [], []; t0 = time.time(); i = 0; f = os.path.join(W, name+".npz"); s.F.execute(); mul(s.psi, np.exp(-.25j*s.k2*s.dt).astype(np.complex64)/s.n**3); s.B.execute()
    while s.t < tmax and time.time()-t0 < wall:
        m, mx, _ = s.step(); i += 1
        if i % every == 0: T.append(s.t); X.append(mx)
        if i % big == 0:
            e = s.energy(); st = s.star(); S.append([s.t, *e, st[0], st[1], st[2]]); np.savez(f, T=T, X=X, S=S, e0=e0, meta=json.dumps(meta)); np.save(os.path.join(W, name+"_last.npy"), s.psi) if i % (20*big) == 0 else None
            if i % (2*big) == 0: k = len(X)//10+1; mm = np.mean((4*math.pi*np.array(X[-big//every:]))**.25)*MU; print("%s t=%.0f M=%.3f K=%.3f V=%.3f E=%.3f  M*(rho)=%.2f M*(half)=%.2f rh/dx=%.2f  %.4f s/step" % (name, s.t, e[0], e[1], e[2], e[1]+e[2], mm, st[1], st[2]/s.dx, (time.time()-t0)/i), flush=True)
    np.savez(f, T=T, X=X, S=S, e0=e0, meta=json.dumps(meta)); np.save(os.path.join(W, name+"_last.npy"), s.psi)
if __name__ == "__main__":
    a = sys.argv; mode = a[1]
    if mode == "box":
        M, L = float(a[2]), float(a[3]); n, seed, tmax, dt = int(a[4]), int(a[5]), float(a[6]), float(a[7]); s = SP(n, L, dt); gauss_field(s, M, seed); nn = M/L**3; tg = .9*math.sqrt(2)/(12*math.pi**3*nn**2*math.log(L)); print("tgr(b=0.9)", tg, "eps", math.sqrt(.75/GAM)/M, "L kJ/2pi", L*math.sqrt(8*math.pi*nn)/2/math.pi); run(s, tmax, "box_M%g_L%g_n%d_s%d" % (M, L, n, seed), dict(M=M, L=L, n=n, dt=dt, tgr=tg, eps=math.sqrt(.75/GAM)/M))
    if mode == "halo":          # halo M L n seed tmax dt [v]: Gaussian cloud with random phases, virial radius for v
        M, L = float(a[2]), float(a[3]); n, seed, tmax, dt = int(a[4]), int(a[5]), float(a[6]), float(a[7]); s = SP(n, L, dt, absorb=.75); s.n0 = 0.; lo, hi = .3*M/(3*math.sqrt(math.pi)), 1.6*M/(3*math.sqrt(math.pi))
        for _ in range(7):          # size of the cloud from the virial condition 2K+W=0 (W with the periodic mean kept out: isolated correction +3 M^2/(5 R_eq) is not applied)
            sr = (lo+hi)/2; gauss_field(s, M, seed, env=np.exp(-s.r**2/4/sr**2)); e = s.energy(); w = e[2]-1.42*M*M/L; lo, hi = (sr, hi) if 2*e[1]+w < 0 else (lo, sr)          # 1.4186 M^2/L: self term of the periodic images (2.837/2)
        print("s", sr, "dx", L/n, "K", e[1], "W", w, "eps", math.sqrt(e[1]/GAM/M**3), "center tgr", .7*math.sqrt(2)/(12*math.pi**3*(M/((2*math.pi)**1.5*sr**3))**2*math.log(2*sr)), flush=True);  run(s, tmax, "halo_M%g_L%g_n%d_s%d" % (M, L, n, seed), dict(M=M, L=L, n=n, dt=dt, sr=sr))
    if mode == "merge":         # merge file1 L1 n1 [file2] d v L n tmax dt name : two saved halos on a grid with the same dx, separation d on x, relative speed v
        f1, f2 = a[2], a[3]; d, v, L, n, tmax, dt, name = float(a[4]), float(a[5]), float(a[6]), int(a[7]), float(a[8]), float(a[9]), a[10]; s = SP(n, L, dt, absorb=.8); s.psi[:] = 0; x = (np.arange(n)-n/2)*L/n; b = float(a[11]) if len(a) > 11 else 0.
        for f, sg in ((f1, -1), (f2, 1)):
            p = np.load(f); k = len(p); r2 = np.abs(p)**2; c = [int(round(float((np.arange(k)*r2.sum(tuple(j for j in range(3) if j != i))).sum()/r2.sum()))) for i in range(3)]; q = np.zeros((n, n, n), np.complex64); o = (n-k)//2; q[o:o+k, o:o+k, o:o+k] = p; q = np.roll(q, (k//2-c[0]+int(round(sg*d/2/s.dx)), k//2-c[1]+int(round(sg*b/2/s.dx)), k//2-c[2]), (0, 1, 2)); s.psi += q*np.exp(-1j*sg*v/2*x)[:, None, None].astype(np.complex64)
        run(s, tmax, name, dict(d=d, v=v, L=L, n=n, dt=dt, b=b))
    if mode == "stars":         # stars N m Rc L n seed tmax dt [gasM]: N stars of mass m, random places in a sphere Rc, random velocities scaled to the virial value; optional Gaussian cloud of waves
        import k1_kinetic as k1; N, ms, Rc, L, n, seed, tmax, dt = int(a[2]), float(a[3]), float(a[4]), float(a[5]), int(a[6]), int(a[7]), float(a[8]), float(a[9]); Mg = float(a[10]) if len(a) > 10 else 0.; s = SP(n, L, dt, absorb=.75); g = np.random.default_rng(seed); lam = ms/k1.S["mu"]; rr = k1.S["r"]; c = np.sqrt(np.maximum(np.gradient(k1.S["m"], rr), 0))/np.maximum(rr, 1e-6); c[:3] = 1.; p = []
        while len(p) < N:
            x = g.normal(size=3); x *= Rc*g.random()**(1/3)/np.linalg.norm(x)
            if all(np.linalg.norm(x-y) > 3.2/lam for y in p): p.append(x)
        p = np.array(p); p -= p.mean(0); v = g.normal(size=(N, 3)); v -= v.mean(0); W_ = -sum(ms**2/np.linalg.norm(p[i]-p[j]) for i in range(N) for j in range(i)) if N > 1 else 0.; v *= math.sqrt(-W_/2/(.5*ms*(v**2).sum())) if N > 1 else 0.
        X = (np.arange(n)-n/2)*L/n; s.psi[:] = 0
        if Mg: gauss_field(s, Mg, seed+100, env=np.exp(-s.r**2/4/(Rc/1.7)**2), v=math.sqrt((Mg+N*ms)/(3*math.sqrt(math.pi)*Rc/1.7)))
        for x, u in zip(p, v): d = np.sqrt((X[:, None, None]-x[0])**2+(X[None, :, None]-x[1])**2+(X[None, None, :]-x[2])**2); s.psi += (lam**2/math.sqrt(4*math.pi)*np.interp(lam*d, rr, c, right=0.)*np.exp(1j*(u[0]*X[:, None, None]+u[1]*X[None, :, None]+u[2]*X[None, None, :])+2j*math.pi*g.random())).astype(np.complex64)
        name = "stars_N%d_m%g_R%g_s%d%s" % (N, ms, Rc, seed, "_gas%g" % Mg if Mg else ""); print(name, "W orbital", W_, "star energies", -GAM*ms**3*N, flush=True); run(s, tmax, name, dict(N=N, m=ms, Rc=Rc, L=L, n=n, dt=dt, W=W_, gas=Mg))
