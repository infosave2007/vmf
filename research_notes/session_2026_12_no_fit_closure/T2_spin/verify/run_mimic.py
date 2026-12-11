import json
from indep_kh import *
mp.mp.dps = 30
EPS = mp.mpf('1e-10')
lA = mp.mpf('2.2016728785467903'); lB = mp.mpf('1.128')
mim = []
for lab, ell, Ms in [("ell_A", lA, [2.0,2.5,3,4,5,6,7,8,10]), ("ell_B", lB, [1.0,1.5,2,3,4,5])]:
    for M in Ms:
        l2 = l2_of(ell, M); rs, am = amax(l2)
        if am <= 0: mim.append((lab, M, 0, None)); print(lab, M, 'no horizon'); continue
        p = isco(am*(1-EPS), l2, nscan=800, return_changes=True)
        aeq = kerr_inv_eta(p['eta'])
        mim.append((lab, M, float(am), float(p['eta']), float(aeq)))
        print("mimic", lab, M, round(float(am),4), round(float(p['r']),4), round(float(p['eta']),4), round(float(aeq),4), [(s, round(r,4)) for s, r in p['pattern']], flush=True)
json.dump(mim, open("verify_mimic.json", "w"), indent=1)
