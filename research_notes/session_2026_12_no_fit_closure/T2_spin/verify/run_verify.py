import json, sys
from indep_kh import *
mp.mp.dps = 30
lA = mp.mpf('2.2016728785467903'); lB = mp.mpf('1.128')
OBJ = [  # independent transcription of literature values (verifier's own memory), [Mc, minus, plus], [a_lo, a_hi]
 ("Cyg X-1", [(21.2,2.2,2.2)], (0.9985,1.0)),
 ("GRS 1915+105", [(12.4,1.8,2.0)], (0.98,1.0)),
 ("GRO J1655-40", [(6.30,0.27,0.27),(5.4,0.3,0.3)], (0.65,0.75)),
 ("LMC X-1", [(10.91,1.41,1.41)], (0.85,0.97)),
 ("M33 X-7", [(15.65,1.45,1.45),(11.4,1.7,3.3)], (0.79,0.89)),
 ("4U 1543-47", [(9.4,1.0,1.0)], (0.70,0.90)),
 ("LMC X-3", [(6.98,0.56,0.56)], (0.09,0.38)),
 ("XTE J1550-564", [(9.10,0.61,0.61)], (0.06,0.54)),
 ("A0620-00", [(6.61,0.25,0.25),(5.86,0.24,0.24)], (-0.07,0.31)),
]
EPS = mp.mpf('1e-10')
def reach(l2):
    rs, am = amax(l2)
    p = isco(am*(1-EPS), l2, nscan=600); q = isco(-am*(1-EPS), l2, nscan=200)
    return am, p, q
def solve_a(l2, am, key, target):
    f = lambda a: isco(a, l2, nscan=300)[key] - target
    lo, hi = -am*(1-EPS), am*(1-EPS)
    if (f(lo) > 0) == (f(hi) > 0): return None
    for _ in range(45):
        m = (lo+hi)/2
        if (f(m) > 0) == (f(hi) > 0): hi = m
        else: lo = m
    return (lo+hi)/2
out = {}
for lab, ell in [("ell_A", lA), ("ell_B", lB)]:
    out[lab] = {}
    for name, masses, (alo, ahi) in OBJ:
        R_obs = (kerr(ahi)[0], kerr(alo)[0]); E_obs = (kerr(alo)[1], kerr(ahi)[1])
        res = []
        for (Mc, Mm, Mp) in masses:
            for M in (Mc-Mm, Mc, Mc+Mp):
                l2 = l2_of(ell, M); am, p, q = reach(l2)
                pr = max(p['r'], R_obs[0]) <= min(q['r'], R_obs[1])
                pe = max(q['eta'], E_obs[0]) <= min(p['eta'], E_obs[1])
                row = {"M": M, "a_max": float(am), "r_min": float(p['r']), "r_max": float(q['r']),
                       "eta_min": float(q['eta']), "eta_max": float(p['eta']), "pass_r": bool(pr), "pass_eta": bool(pe)}
                if name in ("Cyg X-1", "GRS 1915+105") and M == Mc:
                    ar = solve_a(l2, am, 'r', R_obs[1]); ae = solve_a(l2, am, 'eta', E_obs[0])
                    row.update(a_req_r=float(ar), one_minus_r=float(1-ar/am), a_req_eta=float(ae), one_minus_eta=float(1-ae/am))
                if name not in ("Cyg X-1", "GRS 1915+105") and M == Mc:
                    row["a_KH_for_Kerr_r_interval"] = [float(solve_a(l2, am, 'r', R_obs[1]) or mp.nan), float(solve_a(l2, am, 'r', R_obs[0]) or mp.nan)]
                res.append(row)
                print(lab, name, M, round(float(am),5), round(float(p['r']),4), round(float(p['eta']),4), pr, pe,
                      {k: (round(v,6) if isinstance(v,float) else v) for k, v in row.items() if k.startswith(('a_req','one','a_KH'))}, flush=True)
        out[lab][name] = {"R_obs": [float(x) for x in R_obs], "Eta_obs": [float(x) for x in E_obs], "rows": res,
                          "PASS_all_endpoints": all(r['pass_r'] and r['pass_eta'] for r in res)}
# mimic curve (eta-based Kerr-equivalent spin at extremal KH)
mim = []
for lab, ell, Ms in [("ell_A", lA, [2.0,2.5,3,4,5,6,8,10]), ("ell_B", lB, [1.0,1.5,2,3,4,5])]:
    for M in Ms:
        l2 = l2_of(ell, M); rs, am = amax(l2)
        if am <= 0: mim.append((lab, M, 0, None)); continue
        p = isco(am*(1-EPS), l2, nscan=600)
        aeq = kerr_inv_eta(p['eta'])
        mim.append((lab, M, float(am), float(aeq))); print("mimic", lab, M, round(float(am),4), round(float(aeq),4), flush=True)
out["mimic"] = mim
json.dump(out, open("verify_results.json", "w"), indent=1)
