"""(1) two-photon friction with the DECLARED quintic step: does it pass item 3 (against 'only a smoother step helps')?
(2) coupling written for chi itself, not for sqrt(F) chi: Gamma=alpha m^3/m0^2/F and alpha m/F, F=exp(-254) at the release.
(3) constant friction, own estimate."""
from w3_grid import *
def equil(N, G):
    """friction still much faster than everything when m vanishes: <p^2>=T, <u^2> from overdamped freeze; long waves only (k<3H0) and all k up to k(l=2)"""
    c, p = LAW["quintic"]; W, T, m0 = N.W, N.T, N.m0; q = 2*p+1; b = 2*(c*m0)**2/W**(2*p)/G/q; uu = 2*T/G*Gf(1/q)/q*b**(-1/q)
    lo = N.pre*N.kl**3*(N.M[:, 0]**2*uu+N.M[:, 1]**2*T); n = 1/np.expm1(np.minimum(N.kh/T, 700)); hi = N.Ph*(1+n)     # only the momentum half in equilibrium: lower estimate
    return math.sqrt(np.trapezoid(lo, np.log(N.kl)))/N.U.chi0, math.sqrt(np.trapezoid(lo, np.log(N.kl))+np.trapezoid(hi, np.log(N.kh)))/N.U.chi0
def job(a):
    kind, m, al, st, kw = a; U, I = solve_C(m, al, st, **kw); N = Noise(U, I); r = N.rms(al); lF = -N.a.l0
    o = dict(m=m, alpha=al, set=st, window=kw.get("off", (31.5, 33.)), r_shift=-N.d["dphi_dzeta"]/2/math.sqrt(6), main=r["total"], two_photon_quintic=N.rms(al, law="m3")["total"], vacuum=r["vacuum"], lnF_release=N.a.l0)
    c, p = LAW["quintic"]; zq = N.wn/N.wn*(1/(N.wn*N.W)); mr = c*zq**p      # m/m0 where adiabaticity ends
    o["ln_Gamma_over_m_at_quench_if_coupled_to_chi"] = {"m3": math.log(al)+2*math.log(mr)+lF, "m": math.log(al)+lF}
    o["constant_friction_rms_long_and_all"] = equil(N, al*N.m0); return o
if __name__ == "__main__":
    J = [("q", m, a, "pd_dovekie_d1", {}) for m, a in ((1e-16, 1e-20), (1e-16, 3e-21), (1e-15, 1e-22), (1e-15, 1e-20), (1e-15, 1e-19), (2e-15, 1e-20), (3e-15, 1e-20), (1e-13, 1e-20))]
    J += [("q", 1e-15, 1e-20, s, {}) for s in sorted(S) if s != "pd_dovekie_d1"]+[("q", m, 1e-20, "pd_dovekie_d1", dict(off=(31.5, 34.))) for m in (1e-14, 1e-11)]; out = []
    with Pool(2) as p:
        for o in p.imap(job, J): out.append(o); print(json.dumps(o, default=float), flush=True); json.dump(out, open("w6_choices.json", "w"), indent=0, default=float)
