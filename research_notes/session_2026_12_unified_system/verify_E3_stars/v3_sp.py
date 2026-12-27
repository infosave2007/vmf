"""Own 3D Schroedinger-Poisson runs, G=m=hbar=1: i psi_t = -lap psi/2 + U psi, lap U = 4 pi (|psi|^2 - mean).
Strang splitting with scipy.fft, optional absorbing shell. Independent of s1_sp.py of the builder.
Energy ledger: E = K + W with W counted for isolated matter (term 1.41865 M^2/L of periodic images removed); the mass and energy taken by the absorber are the differences.
Modes: box M L n seed tmax dt | cloud M sr L n seed tmax dt rabs | stars N m Rc L n seed tmax dt rabs"""
import os, sys, json, time, math
import numpy as np, scipy.fft as F
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
W = int(os.environ.get("OMP_NUM_THREADS", "1")); OUT = os.environ["VE3_WORK"]; IMG = 2.837297/2

def ground():
    """profile chi with chi(0)=1: chi''+2chi'/r=2 (V-e) chi, V''+2V'/r=chi^2; rho = lam^4 chi(lam r)^2/(4 pi), M = lam*mu"""
    def shot(e, rmax=14., dense=False):
        f = lambda r, y: [y[1], 2*y[2]*y[0]-2*y[1]/r, y[3], y[0]**2-2*y[3]/r]
        ev = lambda r, y: y[0]; ev.terminal = True; e2 = lambda r, y: y[0]-1.2; e2.terminal = True
        return solve_ivp(f, (1e-5, rmax), [1., 0., e, 0.], rtol=1e-10, atol=1e-12, events=[ev, e2], dense_output=dense)
    lo, hi = -1.5, -.5            # node when too deep
    for _ in range(70):
        a = .5*(lo+hi)
        if len(shot(a).t_events[0]): lo = a
        else: hi = a
    s = shot(a, dense=True); r = np.linspace(1e-5, min(7.5, s.t[-1]), 3000); c = np.clip(s.sol(r)[0], 0, None); k = np.argmin(c); c[k:] = c[k] if c[k] > 0 else 0
    mu = np.trapezoid(c**2*r**2, r); return r, c, float(mu)
R0, C0, MU = ground(); GAM = None

class Run:
    def __init__(s, n, L, dt, rabs=None):
        s.n, s.L, s.dt, s.dx = n, L, dt, L/n
        k = 2*np.pi*np.fft.fftfreq(n, s.dx).astype(np.float64); kr = 2*np.pi*np.fft.rfftfreq(n, s.dx)
        s.k2 = (k[:, None, None]**2+k[None, :, None]**2+k[None, None, :]**2).astype(np.float32)
        q = k[:, None, None]**2+k[None, :, None]**2+kr[None, None, :]**2; q[0, 0, 0] = 1; g = -4*np.pi/q; g[0, 0, 0] = 0; s.g = g.astype(np.float32)
        x = (np.arange(n)-n//2)*s.dx; s.x = x; s.r = np.sqrt(x[:, None, None]**2+x[None, :, None]**2+x[None, None, :]**2).astype(np.float32)
        s.half = np.exp(-.25j*s.k2*dt).astype(np.complex64); s.full = (s.half**2); s.t = 0.; s.abs = None
        if rabs: z = np.clip((s.r-rabs)/(L/2-rabs), 0, 1); s.abs = np.exp(-2.*dt*z*z).astype(np.float32)
        s.T, s.X, s.S = [], [], []
    def drift(s, p): f = F.fftn(s.psi, workers=W, overwrite_x=True); f *= p; s.psi = F.ifftn(f, workers=W, overwrite_x=True)
    def pot(s): s.d = s.psi.real**2+s.psi.imag**2; f = F.rfftn(s.d, workers=W); f *= s.g; return F.irfftn(f, s=s.d.shape, workers=W)
    def energy(s):
        U = s.pot(); M = float(s.d.sum(dtype=np.float64))*s.dx**3; Wp = .5*float((U.astype(np.float64)*s.d).sum())*s.dx**3; a = F.fftn(s.psi, workers=W); K = .5*float((s.k2.astype(np.float64)*(a.real**2+a.imag**2)).sum())/s.n**3*s.dx**3
        return M, K, Wp-(IMG*M*M/s.L if s.abs is not None else 0.)
    def star(s):
        """three estimates: central density; quarter-mass radius from the enclosed profile; central density with the parabola through the peak"""
        i = np.unravel_index(np.argmax(s.d), s.d.shape); d = np.roll(s.d, [s.n//2-j for j in i], (0, 1, 2)); c = s.n//2; m0 = MU*(4*np.pi*float(d[c, c, c]))**.25
        h = 14; b = d[c-h:c+h+1, c-h:c+h+1, c-h:c+h+1].astype(float); r = s.r[c-h:c+h+1, c-h:c+h+1, c-h:c+h+1].ravel(); b = b.ravel(); best = None
        for f in np.linspace(.6, 1.6, 101):       # least squares of the ground state inside twice its half-density radius
            lam = f*m0/MU; q = r*lam < 2.6
            if q.sum() < 7: continue
            z = lam**4/(4*np.pi)*np.interp(lam*r[q], R0, C0)**2; e = float(((b[q]-z)**2).sum()/(b[q]**2).sum())
            if best is None or e < best[0]: best = (e, lam*MU)
        return m0, best[1] if best else float("nan"), best[0] if best else float("nan")
    def go(s, tmax, name, every, big, wall):
        t0 = time.time(); s.pot(); s.E0 = s.energy(); s.drift(s.half); n = 0
        while s.t < tmax and time.time()-t0 < wall:
            U = s.pot(); m0 = float(s.d.sum(dtype=np.float64)); s.want = getattr(s, "want", None) or m0; fix = np.float32(math.sqrt(s.want/m0)); s.psi *= fix          # single precision loses norm, put it back
            s.psi *= (np.cos(s.dt*U)-1j*np.sin(s.dt*U)).astype(np.complex64)
            if s.abs is not None: s.want -= float((s.d*(1-s.abs**2)).sum(dtype=np.float64)); s.psi *= s.abs
            s.t += s.dt; n += 1; m = n % big == 0
            if n % every == 0: s.T.append(s.t); s.X.append(float(s.d.max()))
            if m or n == 5:
                s.drift(s.half); e = s.energy(); st = s.star(); s.S.append([s.t, *e, *st]); s.drift(s.half); np.savez(os.path.join(OUT, name+".npz"), T=s.T, X=s.X, S=s.S, E0=s.E0, meta=json.dumps(s.meta))
                print("%s t=%.0f M=%.3f E=%.3f star %.2f fit %.2f (%.3f)  %.3fs/step" % (name, s.t, e[0], e[1]+e[2], *st, (time.time()-t0)/n), flush=True)
            else: s.drift(s.full)
    def noise(s, seed, v): g = np.random.default_rng(seed); a = np.exp(-s.k2/(2*v*v))*np.exp(2j*np.pi*g.random(s.k2.shape)); s.psi = F.ifftn(a.astype(np.complex64), workers=W)
    def norm(s, M): s.psi *= np.float32(math.sqrt(M/(float((np.abs(s.psi)**2).sum(dtype=np.float64))*s.dx**3)))

if __name__ == "__main__":
    a = sys.argv; wall = float(os.environ.get("VE3_WALL", "7200")); mode = a[1]
    if mode == "box":
        M, L, n, seed, tmax, dt = float(a[2]), float(a[3]), int(a[4]), int(a[5]), float(a[6]), float(a[7]); s = Run(n, L, dt); s.noise(seed, 1.); s.norm(M); s.meta = dict(mode=mode, M=M, L=L, n=n, seed=seed, dt=dt); s.go(tmax, "box_M%g_n%d_s%d" % (M, n, seed), 20, 1000, wall)
    if mode == "cloud":         # same physical field in every box: noise is drawn on the grid of the smallest box, multiplied by the envelope and padded with zeros
        M, sr, L, n, seed, tmax, dt, rabs = float(a[2]), float(a[3]), float(a[4]), int(a[5]), int(a[6]), float(a[7]), float(a[8]), float(a[9]); n1, L1 = int(a[10]), float(a[11]); s0 = Run(n1, L1, dt); s0.noise(seed, 1.); s0.psi *= np.exp(-s0.r**2/4/sr**2); s0.norm(M); s = Run(n, L, dt, rabs); s.psi = np.zeros((n, n, n), np.complex64); o = (n-n1)//2; s.psi[o:o+n1, o:o+n1, o:o+n1] = s0.psi; s.meta = dict(mode=mode, M=M, sr=sr, L=L, n=n, seed=seed, dt=dt, rabs=rabs); s.go(tmax, "cloud_M%g_L%g_n%d_s%d" % (M, L, n, seed), 20, 400, wall)
    if mode == "stars":
        N, m, Rc, L, n, seed, tmax, dt, rabs = int(a[2]), float(a[3]), float(a[4]), float(a[5]), int(a[6]), int(a[7]), float(a[8]), float(a[9]), float(a[10]); s = Run(n, L, dt, rabs); g = np.random.default_rng(seed); lam = m/MU; P = []
        while len(P) < N:
            x = g.uniform(-Rc, Rc, 3)
            if np.linalg.norm(x) < Rc and all(np.linalg.norm(x-y) > 4./lam for y in P): P.append(x)
        P = np.array(P); P -= P.mean(0); V = g.normal(size=(N, 3)); V -= V.mean(0); w = sum(m*m/np.linalg.norm(P[i]-P[j]) for i in range(N) for j in range(i)); V *= math.sqrt(w/2/(.5*m*(V**2).sum())); s.psi = np.zeros((n, n, n), np.complex64); x = s.x
        for p, u in zip(P, V): d = np.sqrt((x[:, None, None]-p[0])**2+(x[None, :, None]-p[1])**2+(x[None, None, :]-p[2])**2); s.psi += (lam**2/math.sqrt(4*np.pi)*np.interp(lam*d, R0, C0, right=0.)*np.exp(1j*(u[0]*x[:, None, None]+u[1]*x[None, :, None]+u[2]*x[None, None, :]+2*np.pi*g.random()))).astype(np.complex64)
        s.meta = dict(mode=mode, N=N, m=m, Rc=Rc, L=L, n=n, seed=seed, dt=dt, rabs=rabs, orbital_W=-w); s.go(tmax, "stars_N%d_n%d_s%d" % (N, n, seed), 20, 400, wall)
