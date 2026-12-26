"""Variant C on the (m, alpha) grid: background solved for each point, spectrum at the next bounce, noise for the main and the alternative choices."""
from nmodes import *
from multiprocessing import Pool
VAR = {"main": {}, "no_bath": dict(noT=True), "neutrinos": dict(Tf=.7138), "T/10": dict(Tf=.1), "time_dilation": dict(local=False),
       "two_photon": dict(law="m3"), "two_photon_bose": dict(law="m3bose"), "bosons": dict(law="bose"), "fermions": dict(law="fermi"), "cubic": dict(kind="cubic"), "septic": dict(kind="septic"), "smooth": dict(kind="smooth"),
       "two_photon+septic": dict(law="m3", kind="septic"), "two_photon+smooth": dict(law="m3", kind="smooth"), "fermions+septic": dict(law="fermi", kind="septic"), "fermions+smooth": dict(law="fermi", kind="smooth")}
def job(a):
    m, al = a
    try:
        U, I = point_C(m, al); P = Point(U, I); Td = tdec(al, m, I["Eb"]); mG = m*I["Eb"]**2/MPL
        r = dict(m=m, alpha=al, m_GeV=mG, T_dec_GeV=Td, item4=bool(5e-3 < Td < mG), P=U.P, N0=I["N0"], n_end=P.nb, C_fit=249*AS**-1*P.As, A_s_at_C249=P.As, delta_fit=P.dl, **{k: float(v) for k, v in P.d.items()},
                 r_shift=-P.d["dphi_dzeta"]/2/math.sqrt(6), m0_over_H0=m/P.H0, T_over_H0=P.T/P.H0, H_release_over_H0=P.rel["H"]/P.H0, window_H0=float((U.off[1]-U.off[0])*P.wq*P.H0), k_l2_over_H0=P.kl(2)/P.H0)
        keep = {}
        for v, kw in VAR.items():
            q, d = P.run(**kw); r[v] = q
            if v == "main": j = np.r_[0:36:3, 36:len(d["n"]):12]; keep[v] = {x: [float("%.5g" % y) for y in d[x][j]] for x in d}
        r["spectra"] = keep; return r
    except Exception as e: return dict(m=m, alpha=al, fail=repr(e)[:200])
def slim(x):
    """five digits, to keep the file small"""
    return {k: slim(v) for k, v in x.items()} if isinstance(x, dict) else [slim(v) for v in x] if isinstance(x, list) else x if isinstance(x, (bool, str, int)) or x is None else float("%.5g" % x)
if __name__ == "__main__":
    out = []; jobs = [(m, a) for m in (1e-14, 1e-17, 1e-15, 1e-13, 1e-12, 1e-11) for a in (1e-20, 1e-6, 1e-10, 1e-14, 1e-18, 1e-22, 1e-24)]
    jobs = [j for j in jobs if tdec(j[1], j[0], 2.2e16) > 5e-3 and (j[1] > 1e-23 or j[0] >= 1e-14)]
    with Pool(2) as p:
        for r in p.imap(job, jobs):
            out.append(r); print({k: (v if not isinstance(v, dict) else {x: float("%.3g" % v[x]) for x in ("rms_vacuum", "rms_thermal", "rms_total", "factor_l2", "n_long")}) for k, v in r.items() if k != "spectra"}, flush=True); json.dump(slim(out), open("n1_grid_C.json", "w"))
