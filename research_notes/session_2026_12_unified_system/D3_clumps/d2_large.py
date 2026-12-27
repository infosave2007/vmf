"""Large clumps: same kinetic problem as d2_kinetic, solved by following outgoing N backward in time with random Landau-Zener branching (no grid, no numerical diffusion). Between zeros of cos t the motion uses the period-averaged energy.
f=(1-P)f(x,p)+P(1-f(x,-p)) is sampled exactly: on a branching the sign flips and the momentum is reversed; outside f=0."""
import os, sys, json, math, time
sys.dont_write_bytecode = True; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); C2 = np.cos((np.arange(6)+.5)*math.pi/12)**2
def ratio(g0, R, MN=.25, n=24000, seed=3):
    rng = np.random.default_rng(seed); Em = 1.05*g0+1.5; m2m = 1.2*g0+.5; u = rng.random((2, n)); w2 = u[0]**1.5*m2m; jac = 1.5*u[0]**.5*m2m; A2 = MN*MN+w2; Mp = np.sqrt(A2); E = Mp+u[1]*(Em); p = np.sqrt(E*E-A2); x = np.full(n, 3.6*R*1.); q = p.copy(); s = np.ones(n); c = np.zeros(n); alive = np.arange(n); g2 = lambda z: g0*g0*np.exp(-z*z/R/R)
    def rhs(z, q, a): G = g2(z); e = np.sqrt(q[:, None]**2+a[:, None]+G[:, None]*C2); return q*np.mean(1/e, 1), G*z/R/R*np.mean(C2/e, 1)
    h = math.pi; it = 0
    while len(alive) and it < 400*R/h+2000:
        z, k, a = x[alive], q[alive], A2[alive]; k1 = rhs(z, k, a); k2 = rhs(z-h/2*k1[0], k-h/2*k1[1], a); k3 = rhs(z-h/2*k2[0], k-h/2*k2[1], a); k4 = rhs(z-h*k3[0], k-h*k3[1], a); z = z-h/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]); k = k-h/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
        P = np.exp(-math.pi*(k*k+a)/np.maximum(np.sqrt(g2(z)), 1e-300)); j = rng.random(len(z)) < P; ii = alive[j]; c[ii] += s[ii]; s[ii] *= -1; k = np.where(j, -k, k); x[alive], q[alive] = z, k; alive = alive[~((abs(z) > 3.7*R) & (z*k < 0))]; it += 1
    f = c; eps = 4/(2*math.pi)*E*f*Em; I = eps*jac/2                     # int p dp = int d(p^2)/2
    k = 16/math.sqrt(1-4*MN*MN)/(g0*g0*R*math.sqrt(math.pi)); return dict(g0=g0, R=R, ratio=float(k*I.mean()), error=float(k*I.std()/math.sqrt(n)), formula=.107*g0*(1+math.log(1+R/math.sqrt(max(g0, 1))))/R, left=int(len(alive)))
if __name__ == "__main__":
    out = []; t = time.time()
    for g, R in ((3., 40.), (10., 10.), (1., 40.), (1., 400.), (3., 400.), (10., 100.), (30., 40.), (30., 400.), (100., 100.), (300., 400.), (1000., 400.), (1., 4000.)):
        out.append(ratio(g, R, n=24000 if R < 1e3 else 6000)); print({k: float("%.3g" % v) for k, v in out[-1].items()}, "%.0f s" % (time.time()-t), flush=True); json.dump(out, open(os.path.join(HERE, "d2_large.json"), "w"), indent=0)
