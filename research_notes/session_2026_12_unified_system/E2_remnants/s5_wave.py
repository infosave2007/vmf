"""Wave relaxation of the remnants (not in the rule of BRIEF_E, reported next to it). After the relaxation time (arXiv:1804.05857) a halo is assumed to expand steadily, dlnR/dt = zeta/t_relax (balanced evolution as in star clusters; energy needed is only the binding energy). zeta=1 is an ASSUMPTION in favour of the model; z1_wave.py measures it in small 3D Schroedinger-Poisson runs.
left_w: share of the clump left at the time T with decay and expansion together."""
from dec import *
from scipy.integrate import solve_ivp
def left_w(m, al, rho, M, kind, T, zeta=1.):
    g0, R0, v0 = clump(m, al, rho, M); q0 = R0*v0; tr0 = .047*R0/v0*q0**3/m*GEVS; G = al*m/GEVS; t0 = GEVS/(first(m)[0]*m)*.67/math.sqrt(rho)
    def f(x, y):                                      # x=ln t, y=(ln M, ln R) relative
        a, r = max(y[0], -60), min(max(y[1], -5), 60); t = math.exp(x); g, R, v = g0*math.exp((a-3*r)/2), R0*math.exp(r), v0*math.exp((a-r)/2); e = float(ratio(np.float64(g), R, v, kind)); q = max(R*v, 1.5); L = max(math.log(q), 1.); z = zeta*t/(tr0*math.exp(a+3*r)/L) if zeta else 0.; w = G*e*t; return [-w, min(w, 1e4)+min(z, 1e4)] if y[0] > -45 else [0., 0.]
    ev = lambda x, y: y[0]+40; ev.terminal = True; T = np.asarray(T); s = solve_ivp(f, (math.log(t0), math.log(T[-1])), [0., 0.], method="LSODA", rtol=1e-6, atol=1e-8, t_eval=np.log(T), events=ev); o = np.zeros(len(T)); n = len(s.t) if s.t is not None else 0
    if n: o[:n] = np.exp(np.maximum(np.asarray(s.y[0]), -300))
    return o
if __name__ == "__main__":
    T = np.geomspace(.1, 1e5, 25)
    for m, al in ((2, 7e-22), (7, 4e-22), (26, 2e-22), (60, 2e-23), (60, 6.5e-22), (127, 3e-24)):
        for j in range(0, 8):
            M = math.exp(min(j, 2)*2.2+max(j-2, 0)*1.6); r = math.exp(-3*j); tr = T_rh(m, al); s = "%4g %.1e gen %d trel %.1e s |" % (m, al, j, t_relax(m, r, M))
            for z in (0, .1, 1.):
                for k in ("fast", "slow"): q = left_w(m, al, r, M, k, T, z)-np.exp(-T*al*m/GEVS); s += " z%g %s need %.0e/%.0e" % (z, k, *[min(9e9, 1/(.75*tr*np.max(np.maximum(q, 1e-300)/L))) for L in (L_any(T), L_pion(T, m, .45))])
            print(s)
