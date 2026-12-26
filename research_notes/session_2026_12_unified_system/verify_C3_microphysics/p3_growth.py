"""Vacuum growth of a massless gauge field, chi F Ftilde/(4 Lambda), own equation in cosmic time (t in 1/m).
A..+H A.+(k/a)(k/a -+ s u.) A=0, s=chi_0/Lambda, chi=chi_0 u. Background: quanta (radiation) + chi, chi_0=0.5, quanta/chi=q at the start H=20 m given by the choice of r0:
r0=3 H^2 is needed at H>>m when chi is frozen; a second run with extra radiation only of 30 percent shows the sensitivity."""
from p0 import *
from scipy.integrate import solve_ivp
from multiprocessing import Pool
def bg(H0=20., Hend=1/400, c0=.5):
    r0 = 3*H0**2-c0*c0/2
    H = lambda y: math.sqrt(max(r0*math.exp(-4*y[2])+c0*c0*(y[1]**2+y[0]**2)/2, 0)/3)
    f = lambda t, y: [y[1], -3*H(y)*y[1]-y[0], H(y)]
    e = lambda t, y: H(y)-Hend
    e.terminal = True
    s = solve_ivp(f, (0, 1e4), [1., 0., 0.], method="DOP853", rtol=1e-10, atol=1e-12, events=e, dense_output=True); return s, H, r0
def run(a):
    s, npt = a; b, H, r0 = bg(); te = b.t[-1]; ts = np.concatenate([[0], np.geomspace(.3, te, 260)]); Y = b.sol(ts)
    # comoving k normalised to a=1 at start; at H=m a=sqrt(20)
    ks = np.geomspace(.03*s, 1.3*s, npt)*20**.5; L = np.full((2, npt, len(ts)), -300.)
    for j, sg in enumerate((1, -1)):
        for i, k in enumerate(ks):
            # two real solutions: energy per mode normalised to vacuum (|a E|^2+|k A|^2)/k; the log is taken out by restarts
            z = np.array([1., 0., 0., 1.]); g = 0.; t0 = 0.
            def f(t, z):
                u, up, n = b.sol(t); p = k*math.exp(-n); w = p-sg*s*up
                return [p*z[1], -w*z[0], p*z[3], -w*z[2]]      # d/dt with E=A'/k (conformal), exact because A''=-k(k-+..)A
            for q in range(1, len(ts)):
                r = solve_ivp(f, (ts[q-1], ts[q]), z, method="DOP853", rtol=1e-7, atol=1e-10); z = r.y[:, -1]; c = np.linalg.norm(z); z = z/c; g += math.log(c); L[j, i, q] = 2*g+math.log(1/4)
    en = np.log(ks)[None, :, None]*4-math.log(2*math.pi**2)+L; mx = en.max(axis=(0, 1)); rho = np.array([np.trapezoid(np.exp(en[:, :, q]-mx[q]).sum(0), np.log(ks)) for q in range(len(ts))])
    lr = (mx+np.log(rho)-4*Y[2])/math.log(10); rc = np.log10(.5**2*(Y[0]**2+Y[1]**2)/2); d = lr-rc; i = int(np.argmax(d[1:]))+1
    return dict(s=s, log10_ratio_times_MPl2_over_m2=float(d[i]), a_at_max_over_a_Heqm=float(math.exp(Y[2, i])/20**.5), log10_ratio_at_first_crossings=float(d[np.searchsorted(ts, 12.)]))
if __name__ == "__main__":
    S = [12., 18., 22., 26., 31.]
    with Pool(1) as p: R = p.map(run, [(s, 14) for s in S], chunksize=1)
    x = [r["s"] for r in R]; y = [r["log10_ratio_times_MPl2_over_m2"] for r in R]; out = {"runs": R, "thresholds": []}
    for r in R: print(r)
    G = (5.96/.7)**2*HS
    def smax(m, thr): return float(np.interp(math.log10(thr)+2*math.log10(MP/m), y, x))
    for m in (.05, 2., 200., 2e3, 1.2e4, 3e4, 6e4):
        s = smax(m, .01); out["thresholds"].append(dict(m_GeV=m, chi0_over_Lambda=s, chi0_over_Lambda_thr1=smax(m, 1.), Gamma_over_limit=m**3*s*s/64/math.pi/CH0**2/G)); print(out["thresholds"][-1])
    ms = np.geomspace(1e3, 1e5, 400); g = [m**3*smax(m, .01)**2/64/math.pi/CH0**2/G for m in ms]; out["m_min_vacuum_GeV"] = float(np.exp(np.interp(0, np.log(g), np.log(ms)))); print(out["m_min_vacuum_GeV"])
    # conducting plasma: growth per half period (chi./Lambda)^2/(4 sigma m)=1 with sigma=s T; heat up to that T must stay below 1 percent of m^2 chi0^2/2
    out["plasma"] = {}
    for sg in (20., 60., 200.):
        def F(m): Tm = (.01*m*m*CH0**2/2*30/math.pi**2/106.75)**.25; s2 = 4*sg*Tm/m; return m**3*s2/64/math.pi/CH0**2/G
        lo = [float(np.exp(np.interp(math.log(z), np.log([F(m) for m in np.geomspace(10, 1e4, 300)]), np.log(np.geomspace(10, 1e4, 300))))) for z in (1., 10.)]; out["plasma"][str(sg)] = lo
    print(out["plasma"]); save("p3_growth.json", out)
