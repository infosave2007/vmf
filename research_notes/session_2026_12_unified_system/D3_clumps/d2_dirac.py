"""Emission of N from a localised oscillating clump delta(x)cos(mt): Dirac equation for all relevant vacuum states, no perturbation theory, Pauli blocking and escape included.
Units m=1, g(x)=y delta(x). Planar clump: 4 anticommuting matrices reduce to sx p+sz Mp+sy g with Mp^2=M_N^2+p_perp^2, two copies.
Result: ratio of the energy loss rate to the perturbative width, ratio = 16/beta int p dp eps(Mp)/int g^2 dx (independent of y at fixed g)."""
import os, sys, json, math, time
sys.dont_write_bytecode = True; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy import fft as sf
HERE = os.path.dirname(os.path.abspath(__file__))
def eps(Mp, g0, R, prof="gauss", sv=0., Lh=0., seed=1, dtf=1., T=None, dxf=1., halfE=False):
    """energy (particles and antiparticles) emitted per unit time by the one-dimensional problem, slope over the second half of the run; also the occupation peak"""
    size = Lh if prof == "random" else R; T = T or (6*size+40); L = T+(2.2*Lh if prof == "random" else 9*R)+20; kc = 1.4*g0*(2 if prof == "random" else 1)+2.; dx = min(.5, math.pi/(2*kc+1))*dxf; n = sf.next_fast_len(int(L/dx)+1); L = n*dx; x = (np.arange(n)-n//2)*dx
    k = 2*math.pi*sf.fftfreq(n, dx); E = np.sqrt(k*k+Mp*Mp); per = 2*math.pi; ns = int(max(48, 24*max(1., (g0*(2 if prof == "random" else 1)+1)/1.5))*dtf); dt = per/ns; nper = int(T/per)
    if prof == "gauss": a = g0*np.exp(-x*x/2/R/R); b = 0*a
    else:            # random waves with velocity spread sv inside a smooth envelope of half-length Lh; psi complex, rms amplitude g0
        r = np.random.default_rng(seed); q = r.normal(0, sv, 200); c = (r.normal(size=200)+1j*r.normal(size=200))/math.sqrt(400)*math.sqrt(2)*g0/math.sqrt(1); env = np.exp(-(x/Lh)**8/2); psi = env*(np.exp(1j*np.outer(x, q))@c)/math.sqrt(1); a, b = psi.real, psi.imag
    # negative-energy free states with |k|<kc
    idx = np.where(abs(k) < kc)[0]; st = np.zeros((len(idx), 2, n), complex); un = lambda k, s: None
    e = E[idx]; # eigenvector of sx k + sz M with energy -E: (k, -(E+M))/norm
    nr = np.sqrt(k[idx]**2+(e+Mp)**2); st[np.arange(len(idx)), 0, idx] = k[idx]/nr; st[np.arange(len(idx)), 1, idx] = -(e+Mp)/nr
    nrm = np.sqrt(k*k+(E+Mp)**2); up = np.array([(E+Mp)/nrm, k/nrm])                  # positive-energy projection
    c, s = np.cos(E*dt), np.sin(E*dt)/E; ch, sh = np.cos(E*dt/2), np.sin(E*dt/2)/E
    def kin(z, c, s): u, v = z[:, 0], z[:, 1]; return np.stack([(c-1j*s*Mp)*u-1j*s*k*v, (c+1j*s*Mp)*v-1j*s*k*u], 1)
    rec = []; ramp = 2
    # start at a zero of cos: t=-pi/2 so that g=sin t
    for p in range(nper):
        for i in range(ns):
            t = (p*ns+i+.5)*dt; A = min(1., t/per/ramp); th = dt*A*(a*math.sin(t)+b*math.cos(t) if prof == "random" else a*math.sin(t))
            st = kin(st, ch, sh) if i == 0 else st; z = sf.ifft(st, axis=-1, overwrite_x=True); cc, ss = np.cos(th), np.sin(th); u = z[:, 0]*cc-z[:, 1]*ss; v = z[:, 1]*cc+z[:, 0]*ss      # exp(-i th sy)
            st = sf.fft(np.stack([u, v], 1), axis=-1, overwrite_x=True); st = kin(st, c, s) if i < ns-1 else kin(st, ch, sh)
        f = (np.abs(up[0]*st[:, 0]+up[1]*st[:, 1])**2).sum(0); rec.append([(p+1)*per, 2*float((f*E).sum()), float(f.sum()), float(f.max())])
    r = np.array(rec); j = len(r)//2; sl = np.polyfit(r[j:, 0], r[j:, 1], 1)[0]; sn = np.polyfit(r[j:, 0], r[j:, 2], 1)[0]; first = np.polyfit(r[j:j+(len(r)-j)//2, 0], r[j:j+(len(r)-j)//2, 1], 1)[0]
    g2 = float(np.sum(a*a+b*b)*dx); return dict(eps=float(sl), pairs=float(sn), eps_third_quarter=float(first), fmax=float(f.max()), int_g2=g2, n=n, states=len(idx), periods=nper)
def ratio(g0, R, MN=.25, npt=6, nb=3, **kw):
    """integral over p_perp^2. Narrow clumps (g0<=.3): the one-quantum edge p_m^2=1/4-M_N^2 is integrated with p^2=p_m^2-s^2, plus a panel above it for the finite width; wide ones: one Gauss-Legendre panel"""
    beta = math.sqrt(1-4*MN*MN); e2 = .25-MN*MN; q, w = np.polynomial.legendre.leggauss(npt)
    if g0 <= .3:
        s = math.sqrt(e2)*(q+1)/2; p2 = e2-s*s; ww = w*math.sqrt(e2)/2*2*s; q, w = np.polynomial.legendre.leggauss(nb); D = 2*g0+1/(kw["Lh"] if "Lh" in kw else R); p2 = np.concatenate([p2, e2+D*(q+1)/2]); ww = np.concatenate([ww, w*D/2])
    else: D = e2+1.2*g0+.12*g0*g0; p2 = D*(q+1)/2; ww = w*D/2
    rows = [eps(math.sqrt(MN*MN+z), g0, R, **kw) for z in p2]; S = lambda k: sum(a*r[k] for a, r in zip(ww, rows))/2; c = 16/beta/rows[0]["int_g2"]
    return dict(g0=g0, R=R, MN=MN, ratio=c*S("eps"), ratio_third_quarter=c*S("eps_third_quarter"), energy_per_pair=S("eps")/S("pairs"), fmax=max(r["fmax"] for r in rows), eps=[r["eps"] for r in rows], p2=p2.tolist(), n=rows[0]["n"], **{k: v for k, v in kw.items() if k in ("sv", "Lh", "seed", "prof")})
if __name__ == "__main__":
    t = time.time(); T = {}
    for lab, a, kw in (("weak field, must give 1", (.02, 10.), {}), ("g=1 R=10", (1., 10.), {}), ("same, half the time step", (1., 10.), dict(dtf=2.)), ("same, finer x", (1., 10.), dict(dxf=.6)), ("same, 9 points in p", (1., 10.), dict(npt=9))):
        T[lab] = ratio(*a, **kw); print(lab, T[lab]["ratio"], T[lab]["ratio_third_quarter"], time.time()-t, flush=True)
    json.dump(T, open(os.path.join(HERE, "d2_test.json"), "w"), indent=0, default=float)
