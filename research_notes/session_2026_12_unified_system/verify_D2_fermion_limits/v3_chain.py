"""Chain delta to N N to plasma: own solver. Integral over production time on a fixed grid in ln a, the expansion rate found by iteration. Units: Gamma_min=1, M_Pl^2 absorbed: 3H^2=rho. Two criteria: A (that of the builder) (rho_delta+rho_N)/rho_r not above a single decay with Gamma_min at T=3..1 MeV; B own: share of energy released below T=3 MeV (integral of Q/(H rho_r)) not above that of the single decay."""
import json, os, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); GM = 4.77e-23; MPL = 2.435e18
KT = math.pi**2/30*10.75/MPL**2/GM**2      # rho_r/(M_Pl^2 Gmin^2)=KT T^4
def cum(y, h): c = np.zeros_like(y); c[1:] = np.cumsum((y[1:]+y[:-1])/2*h, axis=0); return c
def solve(gd, gN, boost, n=1500, span=13., it=60):
    """gN None: instant decay of N"""
    x = np.linspace(0, span, n); h = x[1]-x[0]; a = np.exp(x); H0 = 200*gd; rd0 = 3*H0**2; H = H0*a**-1.5; H = np.maximum(H, H0*(1e-3)**.5*0+H)
    u = math.sqrt(1-1/boost**2) if boost > 1 else 0.; old = None
    if gN: e = np.sqrt(1/boost**2+(u*a[None, :]/a[:, None])**2)      # energy over its value at birth, row t, column birth
    for j in range(it):
        tau = cum(1/H, h)*gd; rd = rd0*a**-3*np.exp(-tau); S = gd*rd/H        # energy per unit ln a
        if gN is None: rN = 0*a; Q = S
        else:
            g = gN/boost/e/H[:, None]*np.tri(n); opt = cum(g, h); opt = opt-np.diag(opt)[None, :]; W = np.tri(n)*np.exp(-np.maximum(opt, 0))*S[None, :]*a[None, :]**3
            w = np.full(n, h); w[0] = h/2; f = W*e; rN = (f@w-np.diag(f)*h/2)*a**-3; r2 = W@w-np.diag(W)*h/2; Q = gN/boost*r2*a**-3/H
        rr = (1e-3*rd0+cum(Q*a**4, h))*a**-4; H2 = np.sqrt((rd+rN+rr)/3); d = np.max(abs(np.log(H2/H))); H = np.exp(.5*np.log(H)+.5*np.log(H2)) if j < 40 else H2
        if d < 1e-7: break
    T = (rr/KT)**.25*1e3; return x, T, rd+rN, rr, Q, d
TG = np.array([3., 2.5, 2., 1.5, 1.])
def marks(s):
    x, T, X, rr, Q, d = s; i = np.argmax(T); lt = -np.log(T[i:]); A = np.exp(np.interp(-np.log(TG), lt, np.log(np.maximum(X[i:]/rr[i:], 1e-290)))); y = np.where(T < 3, Q/rr, 0)[i:]; return A, float(np.trapezoid(y, x[i:]))
def need(gd, boost, ref, crit):
    def bad(l): A, B = marks(solve(gd, math.exp(l), boost)); return np.max(np.log(A/ref[0])) if crit == "A" else math.log(B/ref[1])
    lo, hi = -.7, 7.
    if bad(hi) > 0: return None
    for _ in range(12):
        c = (lo+hi)/2; lo, hi = (lo, c) if bad(c) < 0 else (c, hi)
    return math.exp(hi)
if __name__ == "__main__":
    s = solve(1., None, 1.); ref = marks(s); i = int(np.argmin(abs(np.log(s[2]/s[3])))); o = dict(T_MeV_equality=float(s[1][i]), ratio_at_T=dict(zip(TG.tolist(), ref[0].tolist())), released_below_3MeV=ref[1], residual=float(s[5]), rows=[]); print(o)
    for b, g, w in ((1.1111, 2., 1.10), (1.1111, 1.1, 2.0), (1.1111, 1.02, 5.7), (10., 2., 6.2), (1.6667, 1.3, None), (3., 5., None)):
        r = dict(boost=b, Gdelta=g, builder=w, own_A=need(g, b, ref, "A"), own_B=need(g, b, ref, "B")); o["rows"].append(r); print(r, flush=True); json.dump(o, open(os.path.join(HERE, "v3_chain.json"), "w"), indent=0)
