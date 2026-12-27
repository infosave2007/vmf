"""Emission of fermion pairs from a slab for y delta<m: stationary problem. The field couples a right-moving N (energy 1/2+e) with the left-moving hole of the same momentum; coupling D(x)=g(x)/2, velocity v=2p.
Riccati equation r'=(i/v)[D(1+r^2)-2 e r], r(+inf)=0; pairs per unit time = 2 int de/2pi |r(-inf)|^2. No time evolution, no lattice."""
import os, json, math
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
def pairs(p, g0, R, ne=301):
    v = 2*p; w = 1.2*g0+6*v/R; e = np.linspace(-w/2, w/2, ne)*1.; x = np.linspace(6*R, -6*R, int(max(1500, 400*g0*R/v, 60*w*R/v*4))); h = x[1]-x[0]; r = np.zeros(ne, complex); D = lambda x: g0/2*np.exp(-x*x/2/R/R); f = lambda x, r: 1j/v*(D(x)*(1+r*r)-2*e*r)
    for q in x[:-1]: a = f(q, r); b = f(q+h/2, r+h/2*a); c = f(q+h/2, r+h/2*b); d = f(q+h, r+h*c); r = r+h/6*(a+2*b+2*c+d)
    return 2*np.trapezoid(np.abs(r)**2, e)/2/math.pi
def ratio(g0, R, MN=.25, n=10):
    pm = math.sqrt(.25-MN*MN); q, w = np.polynomial.legendre.leggauss(n); p = pm*(q+1)/2; w = w*pm/2; return 16/(2*pm)*sum(a*b*pairs(b, g0, R) for a, b in zip(w, p))/(g0*g0*R*math.sqrt(math.pi))
if __name__ == "__main__":
    B = {(d["g0"], d["R"]): d["ratio"] for d in json.load(open(os.path.join(HERE, "..", "D3_clumps", "d2_dirac.json"))) if d.get("prof") == "gauss"}; out = []
    for g, R in ((.02, 10.), (.1, 5.), (.1, 10.), (.1, 20.), (.3, 5.), (.3, 10.), (.3, 20.), (.1, 100.), (.03, 400.)): r = ratio(g, R); out.append(dict(g=g, mR=R, own=float(r), builder=B.get((g, R)), builder_law=1/(1+3*g*R), thick_limit=2*math.sqrt(.75)/math.pi**1.5/g/R)); print(out[-1], flush=True)
    # sphere, thick: lines of sight with impact b, all directions; ratio = 8 beta/(pi^1.5 g0 R)
    s = 8*math.sqrt(.75)/math.pi**1.5; print("sphere: ratio*gR =", s, "builder 1.0"); json.dump(dict(slab=out, sphere_times_gR=s), open(os.path.join(HERE, "v5_emission.json"), "w"), indent=0)
