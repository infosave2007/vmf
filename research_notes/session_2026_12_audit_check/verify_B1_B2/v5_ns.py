import json, math, sys, numpy as np
from scipy.optimize import brentq, root, minimize_scalar
from v_rmf import Model, HC
from v_tov import TabEOS, star
FP = {"Lambda_v":0.0360073772712234,"M_N_MeV":939.0,"W0_MeV":859.0,"b3":0.002601942883648162,"b4":-0.0024792738646035933,
"b6_MeV_minus2":1.7132267987396961e-09,"c2_MeV2":2677.147517725519,"g_omega":12.207573350244255,"g_rho":9.965540120602624,
"g_s_ch":9.663486695025494,"lam_W":1.05,"m_omega_MeV":782.6,"m_rho_MeV":775.3,"zeta_RMF":0.0165}
SETS = {
 "NL3": dict(m_s=508.194,m_v=782.501,m_rho=763.0,g_s2=104.3871,g_v2=165.5854,g_rho2=79.6,kappa=3.8599,lam=-0.015905,zeta=0.0,Lambda_v=0.0),
 "FSUGarnet": dict(m_s=496.939,m_v=782.5,m_rho=763.0,g_s2=110.3492,g_v2=187.6947,g_rho2=192.9274,kappa=3.2602,lam=-0.003551,zeta=0.0235,Lambda_v=0.043377),
}
# Douchin-Haensel SLy4 crust table (rho g/cm3, P dyn/cm2) -- published data, retyped from the repo file header (data, not code)
DH = np.array([[1.044e4,9.744e18],[2.622e4,4.968e19],[6.587e4,2.431e20],[1.654e5,1.151e21],[4.156e5,5.266e21],[1.044e6,2.318e22],[2.622e6,9.755e22],[6.588e6,3.911e23],[1.655e7,1.496e24],[4.156e7,5.499e24],[1.044e8,1.959e25],[2.622e8,6.819e25],[6.588e8,2.333e26],[1.655e9,7.888e26],[4.156e9,2.641e27],[1.044e10,8.779e27],[2.622e10,2.900e28],[6.588e10,9.537e28],[1.655e11,3.124e29],[4.000e11,7.640e29],[6.193e11,9.018e29],[1.000e12,1.150e30],[2.000e12,1.940e30],[4.691e12,4.993e30],[9.611e12,1.253e31],[1.496e13,2.335e31],[2.210e13,4.079e31],[3.428e13,7.694e31],[5.206e13,1.430e32],[7.767e13,2.624e32],[1.000e14,3.850e32],[1.269e14,5.560e32]])
CE, CP = DH[:,0]/1.78266192e12, DH[:,1]/1.60217663e33

def core_table(model, nmin=0.075, nmax=1.6):
    ns = np.unique(np.concatenate([np.linspace(nmin,0.24,18), np.linspace(0.26,0.8,28), np.linspace(0.85,nmax,16)]))
    rows = [model.beta(float(n)) for n in ns]
    return np.array([r["prs"] for r in rows]), np.array([r["eps"] for r in rows]), rows

def full_eos(model, **kw):
    P, E, rows = core_table(model, **kw)
    m = CP < 0.98*P[0]
    return TabEOS(np.concatenate([CP[m],P]), np.concatenate([CE[m],E])), rows

def ns_summary(eos, pmax_core):
    pcs = np.geomspace(20, 0.97*pmax_core, 36)
    Ms = [star([eos],[pc],tidal=True)["M"] for pc in pcs]
    i = int(np.argmax(Ms))
    res = minimize_scalar(lambda lp: -star([eos],[math.exp(lp)])["M"], bounds=(math.log(pcs[max(i-1,0)]), math.log(pcs[min(i+1,len(pcs)-1)])), method="bounded", options={"xatol":1e-5})
    Mmax = -res.fun; pc_max = math.exp(res.x)
    def at(Mt):
        lp = brentq(lambda lp: star([eos],[math.exp(lp)])["M"]-Mt, math.log(5), math.log(pc_max), xtol=1e-10)
        return star([eos],[math.exp(lp)], rotation=True)
    out = {"M_max": Mmax, "pc_max": pc_max}
    for Mt in (1.4, 1.3381):
        if Mt < Mmax:
            s = at(Mt)
            L = s["Lambda"]; x = math.log(L)
            fitI = math.exp(1.47 + 0.0817*x + 0.0149*x*x + 2.87e-4*x**3 - 3.64e-5*x**4)
            out["M%.4f"%Mt] = {"R_km": s["R_out"], "Lambda": L, "Ibar": s["Ibar"], "Ibar_YY_fit_from_Lambda": fitI, "rel_dev": s["Ibar"]/fitI-1,
                               "I_1e45_gcm2": s["I_km3"]*1e15*(2.99792458e10**2)/6.67430e-8/1e45}
    return out

if __name__ == "__main__":
    out = {}
    nvg = Model.nvg(FP)
    eos, rows = full_eos(nvg)
    out["NVG_dynamicW"] = ns_summary(eos, eos.pmax); print("NVG dyn", json.dumps(out["NVG_dynamicW"]))
    json.dump(out, open("v5_ns.json","w"), indent=1)
    # ---- pinned W = W0, recalibrated by own code to the same targets (b6, zeta kept) ----
    MN=939.0; n0=0.16
    def build(v):
        c2,c3,c4,gv,gr,Lv = v
        fp = dict(FP); m = Model.nvg(fp, freezeW=True)
        m.c2, m.c3, m.c4, m.gv, m.gr, m.Lv = c2,c3,c4,gv,gr,Lv
        return m
    v0 = [FP["c2_MeV2"], FP["b3"]*MN/3, FP["b4"]/4, FP["g_omega"], FP["g_rho"], FP["Lambda_v"]]
    def resid(u):
        v = [v0[i]*u[i] for i in range(6)]
        m = build(v); n = n0*HC**3
        s0 = m.snm(n0)
        h=1e-3*n0
        K = 9*(m.snm(n0+h)["prs"]-m.snm(n0-h)["prs"])/(2*h*HC**3)
        d=0.02
        S = lambda nn: (m.e_per_a(nn,d)-m.e_per_a(nn,0.0))/d**2
        hh=0.01*n0
        return [s0["prs"]/n/10, (s0["eps"]/n-MN+16.0)/16, s0["M"]/MN-0.62, (K-240)/240, (S(n0)-31)/31, (3*n0*(S(n0+hh)-S(n0-hh))/(2*hh)-60)/60]
    sol = root(resid, [1.0]*6, method="hybr", tol=1e-11)
    print("recal", sol.success, sol.x, max(abs(np.array(resid(sol.x)))))
    mp = build([v0[i]*sol.x[i] for i in range(6)])
    out["pinnedW_recal"] = {"coupling_ratios_c2_c3_c4_gv_gr_Lv": list(map(float, sol.x)), "g_s_ratio": float(sol.x[0]**-0.5), "saturation": {k: float(v) for k,v in mp.saturation().items()}}
    eosp, _ = full_eos(mp)
    out["pinnedW_recal"]["ns"] = ns_summary(eosp, eosp.pmax); print("pinned recal", json.dumps(out["pinnedW_recal"]))
    # pinned W without recalibration
    mf = Model.nvg(FP, freezeW=True)
    out["pinnedW_no_recal_saturation_point"] = {"EA_at_0.16": float(mf.e_per_a(0.16)), "sat": {k: float(v) for k,v in mf.saturation().items()}}
    print(out["pinnedW_no_recal_saturation_point"])
    json.dump(out, open("v5_ns.json","w"), indent=1)
    for k,d in SETS.items():
        m = Model.fsu(d,k)
        e,_ = full_eos(m, nmax=1.6 if k!="NL3" else 1.2)
        out[k] = ns_summary(e, e.pmax); print(k, json.dumps(out[k]))
    json.dump(out, open("v5_ns.json","w"), indent=1)
