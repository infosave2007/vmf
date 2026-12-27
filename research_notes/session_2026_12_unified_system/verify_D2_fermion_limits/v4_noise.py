"""Spread of chi_0 and residual friction with the second engine (verify_C4_joint_point/own.py), not jlib. Also: conformal mass of delta from relic neutrinos in the spread, and response of chi at the bounce to a constant linear source J sqrt(F)(chi-A), J falling as a^-3."""
import os, sys
sys.dont_write_bytecode = True; sys.path.insert(0, "/home/user/vmf/research_notes/session_2026_12_unified_system/verify_C4_joint_point")
from pts import qtab
from own import *
from multiprocessing import Pool
OUT = os.path.dirname(os.path.abspath(__file__)); GEV = 2.2e16**2/2.435e18
def edge(J, law, Tf):
    g = lambda q: log(J.spread(law, al=10**q, Tf=Tf)["total"]/.05); return None if g(-34) > 0 else 10**brentq(g, -34, -12, xtol=.01)
def with_mass(J, M, al=0., law="m", kind="quintic", Tf=1.):
    """P(k)=(k/q)^3 P0(q), q^2=k^2+M^2, M in H_0 at the release; own integral over q above M"""
    u2, v2, wn, fac = quench(kind, J.m0, J.W); pre = J.hb*J.H0**2/2/pi**2; Pl = pre*J.kl**3*(J.Mt2[:, 0]**2*u2/wn+J.Mt2[:, 1]**2*v2*wn); P = np.concatenate([Pl, J.Ph*fac(J.kh/wn)]); q = np.concatenate([J.kl, J.kh])
    s = q > M; q2 = np.geomspace(max(M, q[0])*1.0001, q[-1], 4000); L = np.log(q2); p = np.exp(np.interp(L, np.log(q), np.log(P))); return sqrt(np.trapezoid(p*np.sqrt(1-np.minimum(M/q2, 1)**2), L))/.5
def source(J):
    """u=sqrt(F_release) chi at the bounce for J_release=1: multiply by J/H_0^2"""
    M = J.mod(); l0 = M.lnF(J.pr)[0]; n0 = J.nr-J.nb
    def f(p, y): lv, H, n = J.bg(p); e = n-n0; F = M.lnF(p)[0]-l0; return [J.H0*exp(-3*e-F-lv)*y[1], -J.H0*exp(F/2-lv)]
    y = solve_ivp(f, (J.pr, J.pb), [0., 0.], method="DOP853", rtol=1e-8, atol=1e-10).y[:, -1]; return float(y[0]), float(l0)
def job(a):
    mG, al, f = a; m = mG/GEV; k = dict(m_GeV=mG, alpha=al, fit=f)
    try:
        J = Joint(f, m, al, qtab(), .01544); J.noise_setup(K=60.); u2, v2, wn, fac = quench("quintic", J.m0, J.W); s, l0 = source(J)
        k.update(vacuum=J.spread("closed")["vac"], res_m_photon=edge(J, "m", 1.), res_fermi_nu=edge(J, "fermi", .7138), res_m_nu=edge(J, "m", .7138), T_rel_H0=J.T, H0_eV=J.H0*J.unit*1e9, wn_H0=wn, k2_H0=J.k2()/J.H0, P=J.P, r_shift=J.r, fNL=J.fNL,
                 vacuum_with_thermal_mass={"%.0e" % M: with_mass(J, M) for M in (1e-3, 1., 1e2, 1e4, 1e6, 1e8, 1e10, 1e12)}, source_response=s, lnF_release=l0)
    except Exception as e: k["fail"] = repr(e)[:150]
    return k
if __name__ == "__main__":
    F5 = ["pd_pantheonplus_d1", "pd_dovekie_d1", "pd_desy5_d1", "pd_union3_d1", "pd_d1"]; A = [(26., 1e-22, F5[0]), (2., 1e-22, F5[0]), (30., 1e-22, F5[0]), (1.6, 1e-20, F5[0]), (10., 1e-22, F5[0]), (26., 3.9e-19, F5[0]), (28., 1e-22, F5[0])]+[(26., 1e-22, f) for f in F5[1:]]+[(2., 1e-22, "pd_d1"), (10., 1e-22, "pd_d1"), (30., 1e-22, F5[1])]; out = []
    with Pool(2) as p:
        for r in p.imap(job, A): out.append(r); print({k: ("%.4g" % v if isinstance(v, float) else v) for k, v in r.items()}, flush=True); json.dump(out, open(os.path.join(OUT, "v4_noise.json"), "w"), indent=0, default=float)
