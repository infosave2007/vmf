"""Quanta of phi made by contraction, well and bounce. (a) gauge-invariant pair (u,z) with the cuscuton (rates and canonical norm of the repository, cuscuton_common.py), (b) test field delta phi with V''. Own integration from the bounce in both directions."""
from dlib import *
sys.path.insert(0, "/home/user/infosave2007/cuscuton-cycles/verification")
from cuscuton_common import cuscuton_frame_rates as rates, cuscuton_frame_norm as cnorm
R3 = math.sqrt(3)
def bounce(P, phase, d0xs=0., Ve=.25, back=7.5, fwd=7.5):
    L0 = 1100*(P/40)**2; w = math.pi/P
    def V(p):
        a = L0*math.sin(w*p)**2
        if a > 700: return 0., 0., 0.
        e = -Ve*math.exp(-a); a1 = L0*w*math.sin(2*w*p); a2 = 2*L0*w*w*math.cos(2*w*p); return e, -e*a1, e*(a1*a1-a2)
    f = lambda t, y: [y[1], -R3*math.sin(y[2])*math.cos(y[2])*y[1]-V(y[0])[1], R3/2*y[1]**2, math.sin(y[2])*math.cos(y[2])/R3, math.exp(-y[3])]
    e = lambda t, y: y[3]-back
    e.terminal = True; y0 = [phase, math.sqrt(2*(1+2*d0xs-V(phase)[0])), 0., 0., 0.]; o = dict(method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True, events=e)
    b, g = solve_ivp(f, (0, -1e11), y0, **o), solve_ivp(f, (0, 1e11), y0, **o); return V, b, g
def occ(V, b, g, k, dep=150., mode="cusc"):
    st = lambda t: (b if t < 0 else g).sol(t); aH = lambda y: math.exp(y[3])*math.hypot(y[1], 1e-30)/math.sqrt(6)      # a v as the rate
    def edge(s):
        T = s.t; ok = [t for t in T if k > dep*math.exp(s.sol(t)[3])*max(abs(s.sol(t)[1]), abs(V(s.sol(t)[0])[1])**.5) and abs(t) > .5 and V(s.sol(t)[0])[0] > -1e-9]; return ok[0] if ok else None
    t0, t1 = edge(b), edge(g)
    if t0 is None or t1 is None: return None
    y0 = st(t0); H = lambda y: math.sin(y[2])*math.cos(y[2])/R3
    # variables: canonical pair rotated by k eta is slow deep inside, integrate directly
    if mode == "cusc":
        def f(t, Y):
            y = Y[:5]; v = y[1]; Vv = V(y[0]); h = H(y); a = rates(h, (k*math.exp(-y[3]))**2, v, Vv[1]); u, z = Y[5:7], Y[7:9]; return np.concatenate([[v, -3*h*v-Vv[1], R3/2*v*v, h, math.exp(-y[3])], a[0]*u+a[1]*z, a[2]*u+a[3]*z])
        N = lambda y: np.diag(cnorm((k*math.exp(-y[3]))**2, y[1], math.exp(3*y[3])))
    else:
        def f(t, Y): y = Y[:5]; v = y[1]; Vv = V(y[0]); h = H(y); u, p = Y[5:7], Y[7:9]; a3 = math.exp(3*y[3]); return np.concatenate([[v, -3*h*v-Vv[1], R3/2*v*v, h, math.exp(-y[3])], p/a3, -a3*((k*math.exp(-y[3]))**2+Vv[2])*u])
        N = lambda y: np.diag([math.sqrt(k)*math.exp(y[3]), 1/math.sqrt(k)/math.exp(y[3])])
    n0 = N(y0); M0 = np.linalg.inv(n0); r = solve_ivp(f, (t0, t1), np.concatenate([y0, M0[0], M0[1]]), method="DOP853", rtol=1e-10, atol=1e-13); Y = r.y[:, -1]; T = N(Y[:5])@np.array([Y[5:7], Y[7:9]]); return (float(np.sum(T*T))-2)/4, float(np.linalg.det(T))
KK = 10.**np.arange(-1.7, 1.1001, .05)      # below 0.02 the charge is negligible (k^4) and the bounce clock loses digits; first run with k from 1e-3 showed that
def spec(P, phase, mode, dep=150., ks=KK, back=7.5): V, b, g = bounce(P, phase, back=back, fwd=back); n = [occ(V, b, g, k, dep, mode) for k in ks]; j = [i for i, x in enumerate(n) if x]; k = np.array([ks[i] for i in j]); q = np.array([n[i][0] for i in j]); d = np.array([n[i][1] for i in j]); return k, q, d
if __name__ == "__main__":
    from multiprocessing import Pool
    jobs = [(P, 1.3091, mode, dep, KK, 7.) for P, mode, dep in ((49.15, "cusc", 150.), (49.15, "test", 150.), (47.74, "cusc", 150.), (43.6, "cusc", 150.), (40., "cusc", 150.), (49.15, "cusc", 60.), (49.15, "cusc", 300.))]
    out = []
    R = map(lambda j: spec(*j), jobs)
    for j, (k, n, det) in zip(jobs, R):
        dq = k**4*n/2/math.pi**2; q = float(np.trapezoid(dq, np.log(k))); num = float(np.trapezoid(k**3*n/2/math.pi**2, np.log(k))); out.append(dict(P=j[0], phase=j[1], mode=j[2], depth=j[3], charge=q, number=num, k=k.tolist(), n=n.tolist(), det_minus_1=float(np.max(abs(det-1))))); print(j[:4], "charge", q, "number", num, "det-1", out[-1]["det_minus_1"], "\n  ", [(round(float(a), 3), float("%.3g" % b)) for a, b in zip(k, n)][::4], flush=True)
    json.dump(out, open(os.path.join(D3, "d5_phi_quanta.json"), "w"), indent=0, default=float)
