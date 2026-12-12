import json, math, numpy as np
from v_rmf import Model, HC
FP = {"Lambda_v":0.0360073772712234,"M_N_MeV":939.0,"W0_MeV":859.0,"b3":0.002601942883648162,"b4":-0.0024792738646035933,
"b6_MeV_minus2":1.7132267987396961e-09,"c2_MeV2":2677.147517725519,"g_omega":12.207573350244255,"g_rho":9.965540120602624,
"g_s_ch":9.663486695025494,"lam_W":1.05,"m_omega_MeV":782.6,"m_rho_MeV":775.3,"zeta_RMF":0.0165}
SETS = {
 "NL3": dict(m_s=508.194,m_v=782.501,m_rho=763.0,g_s2=104.3871,g_v2=165.5854,g_rho2=79.6,kappa=3.8599,lam=-0.015905,zeta=0.0,Lambda_v=0.0),
 "FSUGold": dict(m_s=491.5,m_v=782.5,m_rho=763.0,g_s2=112.1996,g_v2=204.5469,g_rho2=138.4701,kappa=1.4203,lam=0.023762,zeta=0.06,Lambda_v=0.03),
 "IU-FSU": dict(m_s=491.5,m_v=782.5,m_rho=763.0,g_s2=99.4266,g_v2=169.8349,g_rho2=184.6877,kappa=3.3808,lam=0.000296,zeta=0.03,Lambda_v=0.046),
 "FSUGold2": dict(m_s=497.479,m_v=782.5,m_rho=763.0,g_s2=108.0943,g_v2=183.7893,g_rho2=80.4656,kappa=3.0029,lam=-0.000533,zeta=0.0256,Lambda_v=0.000823),
 "FSUGarnet": dict(m_s=496.939,m_v=782.5,m_rho=763.0,g_s2=110.3492,g_v2=187.6947,g_rho2=192.9274,kappa=3.2602,lam=-0.003551,zeta=0.0235,Lambda_v=0.043377),
}
out = {}
nvg = Model.nvg(FP)
out["NVG_saturation"] = nvg.saturation()
print("NVG sat", out["NVG_saturation"])
rows = []
for x in [0.5,1,2,3,4,5,6,8,10]:
    r = {"x": x}
    for lab, (a,b) in {"SNM":(0.5,0.5),"PNM":(0.0,1.0)}.items():
        n = x*0.16*HC**3
        s = nvg.solve(a*n, b*n)
        r["W_"+lab] = s["W"]/859.0; r["resid_"+lab] = s["resid"]
        if lab=="SNM":
            r["M_over_MN"] = s["M"]/939.0; r["gW_dW"] = nvg.gW*(s["W"]-859.0); r["Phi"]=s["Phi"]
    rows.append(r); print(r)
out["W_scan"] = rows
ws = [r["W_SNM"] for r in rows if r["x"]>=1]
out["W_spread_n0_to_10n0"] = max(ws)-min(ws)
out["W_change_n0_vs_10n0"] = rows[-1]["W_SNM"]-rows[1]["W_SNM"]
print("spread", out["W_spread_n0_to_10n0"], "change", out["W_change_n0_vs_10n0"])
out["sets"] = {}
for k,d in SETS.items():
    m = Model.fsu(d,k)
    out["sets"][k] = m.saturation(); print(k, out["sets"][k])
json.dump(out, open("v1_bulk.json","w"), indent=1)
