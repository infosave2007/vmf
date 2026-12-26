"""Thermal part from a Langevin equation, mode by mode, against the Boltzmann quadrature used in the grid.

(i)  covariance of u''+Gamma u'+w^2 u=xi, <xi xi>=Gamma w coth(w/2T) delta (fluctuation-dissipation at the mode frequency)
(ii) influence functional without the Markov step: explicit Ohmic bath of N oscillators, exact linear evolution, coupling g(t)^2=Gamma(t)
(iii) friction constant: overdamped regime
Here m0 w is only 300 to 1e5 so that everything can be resolved; the laws used in the grid are then scale free.
"""
from nmodes import *
out = {}
def cov(k, m0, T, al, law="m", kind="quintic", G0=None, w=1.):
    Sh = shape(kind)
    def f(t, y):
        z = max(1-t/w, 1e-9); m = m0*Sh(np.float64(z)); om2 = m*m+k*k; om = math.sqrt(om2); G = friction(law, al, m0, m, T) if G0 is None else G0
        D = G*om/math.tanh(min(om/2/T, 300.)); return [2*y[1], y[2]-om2*y[0]-G*y[1], -2*om2*y[1]-2*G*y[2]+D]
    n = 1/math.expm1(min(math.hypot(m0, k)/T, 700)); o0 = math.hypot(m0, k)
    s = solve_ivp(f, (0, w), [(n+.5)/o0, 0, (n+.5)*o0], method="DOP853" if G0 is None else "Radau", rtol=1e-8, atol=1e-13); return s.y[:, -1]
def bath(k, m0, T, al, N=3000, wmax=None, kind="quintic", w=1.):
    """backward evolution of the observables u(w), p(w) through system plus bath; damping kernel 2 Gamma delta(t) for J=Gamma omega"""
    Sh = shape(kind); wmax = wmax or 6*m0; wj = (np.arange(N)+.5)*wmax/N; cut = np.where(wj < .5*wmax, 1., np.cos(np.pi*(wj/wmax-.5))**2)
    c = wj*np.sqrt(2/math.pi*wmax/N*cut)      # x_j coupled through w_j x_j - c_j g u/w_j ; sum c^2/w^2 cos(w t) = 2 delta(t)
    a = c/wj
    def f(t, Y):                               # observables are linear forms; adjoint of the Hamiltonian flow, run backward in time
        z = max(1-t/w, 1e-9); m = m0*Sh(np.float64(z)); g = math.sqrt(al*m); Y = Y.reshape(2, N+1); q, p = Y
        # u=q0, x_j=q_j ; V=(m^2+k^2)u^2/2+sum (w_j x_j - a_j g u)^2/2
        F = wj*q[1:]-a*g*q[0]; return np.concatenate([p, [-(m*m+k*k)*q[0]+g*np.dot(a, F)], -wj*F])
    # time reversal: the coefficient vector of u(w) is found by evolving (q,p) from the final time backward
    res = []; z0 = m0; W0 = np.concatenate([[math.hypot(m0, k)], wj]); n = 1/np.expm1(np.minimum(W0/T, 700.))+.5
    Ys = []
    for init in ("u", "p"):
        q = np.zeros(N+1); p = np.zeros(N+1)
        if init == "u": p[0] = 1.            # symplectic dual: u(w) = q_i(w) => pairs with p-kick
        else: q[0] = 1.
        s = solve_ivp(f, (w, 0), np.concatenate([q, p]), method="DOP853", rtol=1e-8, atol=1e-10); Ys.append(s.y[:, -1].reshape(2, N+1))
    C = lambda A, B: float(np.sum(A[1]*B[1]*n/W0+A[0]*B[0]*n*W0))
    return C(Ys[0], Ys[0]), -C(Ys[0], Ys[1]), C(Ys[1], Ys[1])
if __name__ == "__main__":
    rows = []
    for m0, T, al, k in ((3e3, 300., .1, 1.), (3e3, 300., .1, 30.), (3e3, 300., .1, 300.), (3e3, 100., .02, 1.), (3e4, 300., .01, 1.), (3e4, 300., .01, 100.), (3e4, 300., .01, 1000.), (1e5, 1e3, .001, 10.),
                         (1e5, 1e3, 1e-2, .3), (1e5, 1e3, 1e-3, .3), (1e5, 3e3, 1e-4, .3)):
        y = cov(k, m0, T, al); nB = occupation(k, m0, 1., T, al); u, p = quench(k, m0, 1.); e = lambda uu, pp: (k*uu+pp/k)
        rows.append(dict(m0=m0, T=T, alpha=al, k=k, factor_langevin=e(y[0], y[2]), factor_quench_times_boltzmann=(1+2*nB)*e(abs(u)**2, abs(p)**2), n_boltzmann=nB, factor_thermal_only=1+2*nB, quench=e(abs(u)**2, abs(p)**2)))
        rows[-1]["ratio"] = rows[-1]["factor_langevin"]/rows[-1]["factor_quench_times_boltzmann"]; print(rows[-1], flush=True)
    out["markov"] = rows; rows = []
    for m0, T, al, k, N in ((300., 30., .1, 1., 1500), (300., 30., .1, 10., 1500), (300., 30., .1, 60., 1500), (1000., 100., .05, 1., 4000), (1000., 100., .05, 30., 4000)):
        b = bath(k, m0, T, al, N); y = cov(k, m0, T, al); e = lambda uu, pp: (k*uu+pp/k); nB = occupation(k, m0, 1., T, al); u, p = quench(k, m0, 1.)
        rows.append(dict(m0=m0, T=T, alpha=al, k=k, N=N, factor_bath=e(b[0], b[2]), factor_langevin=e(y[0], y[2]), factor_quench_times_boltzmann=(1+2*nB)*e(abs(u)**2, abs(p)**2))); rows[-1]["bath_over_langevin"] = rows[-1]["factor_bath"]/rows[-1]["factor_langevin"]; print(rows[-1], flush=True)
    out["explicit_bath"] = rows; rows = []
    for G0, k in ((1e2, 1.), (1e4, 1.), (1e4, 30.), (1e4, 300.), (1e6, 1.), (1e6, 300.)):
        m0, T = 3e4, 1e6; y = cov(k, m0, T, 0., G0=G0); zf = brentq(lambda z: math.log((m0*shape("quintic")(z))**2*z/G0), 1e-6, .99) if G0 > 100 else None
        est = T/(k*k+(m0*shape("quintic")(zf))**2) if zf else None; rows.append(dict(Gamma=G0, k=k, uu=y[0], pp=y[2], pp_over_T=y[2]/T, uu_estimate=est, factor=k*y[0]+y[2]/k, factor_if_equilibrium=2*T/k)); print(rows[-1], flush=True)
    out["constant_friction"] = rows
    json.dump(out, open("n0_langevin.json", "w"), indent=1, default=float)
