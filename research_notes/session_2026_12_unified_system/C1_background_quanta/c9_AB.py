"""Slow decay for A and B with the background solved at each alpha: E_b (A_s), delta (n_s), m (freeze point) refitted. F as V7, C=1, P=40; chi quanta q=1.34 hbar and gravitons included as radiation."""
from cfit import *
from multiprocessing import Pool
KW = {"A": (dict(chi0=.5, m=7.3e-11), 5.8e15), "B": (dict(chi0=.6, f=.2, m=2.7e-11), 2.5e15)}
def job(a):
    lab, al, fit = a; kw, E = KW[lab]; kw = dict(kw); st = FITS[fit]; ph = 1.309018009; q = 1.341+2*Q1T
    try:
        N1 = None
        for it in range(8):
            sp = Spec(0., E); U, I = vbg.tune(st, Eb=E, al=al, R0=q*HB(E), P=40., C=1., phase=ph, **kw); kw["m"] = U.m
            if N1 is None: N1 = dN(U, I, names=("radiation",))["N1"]
            kp = I["H0"]*math.exp(I["N0"])*PIV/(I["h"]/2997.92458); dl, Pc = sp.solve(kp, 40.); n = E*(AS/(N1*N1*Pc))**.25; done = abs(n/E-1) < 1e-6; E = n
            if done: break
        o = U.cyc(ph, U.chi0); d = dN(U, I, names=("radiation", "today")); T = T_dec(U.m, al, E); c = chain(U, I, 5)
        return a, dict(alpha=al, E_b=E, m=U.m, m_GeV=MASS(U.m, E), delta=dl, N0=I["N0"], N_cycle=o["n_end"], T_dec_GeV=T, T_dec_over_m=T/MASS(U.m, E), k_l2_next_over_T=9.14e-34*math.exp(o["n_end"])/2.348e-4,
                       N1=d["N1"], R_today=d["R_today"], r_shift=-d["dphi_dzeta"]/2/math.sqrt(6), fNL=d["fNL_rad"], S_over_zeta=d["S_over_zeta"], dNeff_gravitons_max=6.1429*2*Q1T*HB(E)/o["R"], A_s_check=d["N1"]**2*Pc, cycles=len(c), phase_change=[abs(c[i+1][0]-c[i][0]) for i in range(len(c)-1)])
    except Exception as e: return a, {"fail": type(e).__name__+" "+str(e)[:100]}
if __name__ == "__main__":
    out = {}; J = [(l, 10.**-j, "pd_dovekie_d1") for l in "AB" for j in (6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26)]
    spec_table(0.)
    with Pool(2) as p:
        for a, r in p.imap(job, J):
            out[f"{a[0]}:{a[1]:.0e}"] = r; print(a, r.get("fail") or "E %.4g m %.4g N0 %.2f T %.3g T/m %.2g k/T %.4g R %.4f rs %.4f fNL %.2f S %.1e cyc %d" % tuple(r[x] for x in ("E_b", "m", "N0", "T_dec_GeV", "T_dec_over_m", "k_l2_next_over_T", "R_today", "r_shift", "fNL", "S_over_zeta", "cycles")), flush=True)
            json.dump(out, open(HERE/"c9_AB.json", "w"), indent=0, default=float)
