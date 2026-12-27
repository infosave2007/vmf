"""Wide clumps, y delta>m: classical motion of N with energy sqrt(p^2+Mp^2+g(x)^2 cos^2 t) between zeros of cos t, Landau-Zener mixing with the negative branch at every zero, Pauli blocking kept.
Planar clump as in d2_dirac; units m=1. f(x,p)->(1-P)f(x,p)+P(1-f(x,-p)), P=exp(-pi(p^2+Mp^2)/g(x)). Same definition of the ratio to the perturbative width."""
import os, sys, json, math, time
sys.dont_write_bytecode = True; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.ndimage import map_coordinates
HERE = os.path.dirname(os.path.abspath(__file__))
def eps(Mp, g0, R, nx=241, npg=361, T=None, sub=None):
    X = 5.*R; pm = 1.6*g0+3; u = np.linspace(-1, 1, npg); a = 6.; k = math.sqrt(g0); P0 = k*2; s0 = math.asinh(pm/P0); p = P0*np.sinh(u*s0); x = np.linspace(-X, X, nx); XX, PP = np.meshgrid(x, p, indexing="ij"); gx = lambda z: g0*np.exp(-z*z/2/R/R)
    # backward flow over half a period, t from pi/2 to 3pi/2 (cos t = 0 at both ends)
    nt = sub or max(40, int(10*math.sqrt(g0))); h = math.pi/nt; z, q = XX.copy(), PP.copy(); A2 = Mp*Mp; tt = np.arange(nt+1)*h
    def rhs(z, q, t): g = gx(z); c2 = math.sin(t)**2; E = np.sqrt(q*q+A2+g*g*c2); return q/E, g*g*z/R/R*c2/E          # dp/dt=-dE/dx=+g^2 x/R^2 c2/E
    for i in range(nt):
        t = math.pi-tt[i]; k1 = rhs(z, q, t); k2 = rhs(z-h/2*k1[0], q-h/2*k1[1], t-h/2); k3 = rhs(z-h/2*k2[0], q-h/2*k2[1], t-h/2); k4 = rhs(z-h*k3[0], q-h*k3[1], t-h); z = z-h/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]); q = q-h/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
    ix = (z+X)/(2*X)*(nx-1); ip = (np.arcsinh(q/P0)/s0+1)/2*(npg-1); PL = np.exp(-math.pi*(PP**2+A2)/np.maximum(gx(XX), 1e-300)); E = np.sqrt(PP**2+A2); wp = np.gradient(p); dx = x[1]-x[0]; f = np.zeros_like(XX); T = T or 14*R+40; n = int(T/math.pi); out = []; esc = 0.; n0 = 0.; keep = np.array([1.]*nx); edge = abs(x) > 4.6*R
    # energy balance: energy created in the grid between steps plus the outflow; measured as energy leaving through |x|=4R, where g is gone
    Fin = []; inb = abs(x) < 4*R
    for i in range(n):
        f = map_coordinates(f, [ix, ip], order=1, mode="constant", cval=0.); f = (1-PL)*f+PL*(1-f[:, ::-1]); Ein = float((f[inb]*E[inb]*wp).sum()*dx/2/math.pi*2); j = np.argmin(abs(x-4*R)); fl = float((f[j]*np.maximum(PP[j], 0)*wp).sum()/2/math.pi*2*2); num = float((f[j]*np.maximum(PP[j]/E[j], 0)*wp).sum()/2/math.pi*2); Fin.append((fl, num, Ein))
    F = np.array(Fin); m = len(F)*3//4; return dict(eps=float(F[m:, 0].mean()), pairs=float(F[m:, 1].mean()), eps_early=float(F[len(F)//2:m, 0].mean()), fmax=float(f.max()))
def ratio(g0, R, MN=.25, npt=8, **kw):
    beta = math.sqrt(1-4*MN*MN); D = .25+1.6*g0; q, w = np.polynomial.legendre.leggauss(npt); p2 = D*(q+1)/2; w = w*D/2; r = [eps(math.sqrt(MN*MN+z), g0, R, **kw) for z in p2]; S = lambda k: sum(a*b[k] for a, b in zip(w, r))/2
    return dict(g0=g0, R=R, ratio=16/beta*S("eps")/(g0*g0*R*math.sqrt(math.pi)), early=16/beta*S("eps_early")/(g0*g0*R*math.sqrt(math.pi)), energy_per_pair=S("eps")/S("pairs"), last_point_share=w[-1]*r[-1]["eps"]/2/S("eps"))
if __name__ == "__main__":
    out = []; t = time.time()
    for g, R in ((1., 10.), (1., 20.), (3., 5.), (3., 10.), (3., 20.), (3., 40.), (10., 5.), (10., 10.)): out.append(ratio(g, R)); print(out[-1], time.time()-t, flush=True)
    json.dump(out, open(os.path.join(HERE, "d2_kinetic_test.json"), "w"), indent=0)
