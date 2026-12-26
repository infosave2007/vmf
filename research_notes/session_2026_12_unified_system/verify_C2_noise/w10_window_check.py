"""Why w6 gives 0.464 and the builder 0.539 for the window (31.5,34): the free state for 3<k/H0<1000 taken at the turnaround (w3) or at the release (here, transfer matrix)."""
from w3_grid import *
def job(off):
    try:
        U, I = solve_C(1e-14, 1e-20, off=off); N = Noise(U, I); a = N.a; o = dict(window=off, main_w3=N.rms(1e-20)["total"], two_photon_w3=N.rms(1e-20, law="m3")["total"]); H0 = a.H0
        g = np.geomspace(3, 300, 24); M = [a.tr(k*H0) for k in g]; P = N.nm*a.hb*math.exp(-a.l0)*np.array([(k*H0)**3/2/math.pi**2*(x*x/2/(k*H0)+y*y*k*H0/2) for k, (x, y) in zip(g, M)])
        o["old_over_new_at_k"] = {("%.3g" % k): float(np.interp(math.log(k), np.log(N.kh), N.Ph)/p) for k, p in zip(g[::4], P[::4])}
        j = N.kh < 300; N.Ph[j] = np.exp(np.interp(np.log(N.kh[j]), np.log(g), np.log(P))); r = N.rms(1e-20); o.update(main_fixed=r["total"], two_photon_fixed=N.rms(1e-20, law="m3")["total"]); L = np.log(N.k); w = N.k <= 3; Pt = (1+2*N.n)*N.P
        o["n"] = float(N.n[0]); N.rms(1e-20); o["share_of_k_above_3H0"] = float(np.trapezoid(((1+2*N.n)*N.P)[~w], L[~w]))/(.5*o["main_fixed"])**2; return o
    except AssertionError as e: return dict(window=off, fail=str(e))
if __name__ == "__main__":
    out = [job(w) for w in ((31.5, 33.), (31.5, 34.), (32.5, 34.), (31.5, 34.5))]
    for o in out: print(json.dumps(o, default=float))
    json.dump(out, open("w10_window_check.json", "w"), indent=1, default=float)
