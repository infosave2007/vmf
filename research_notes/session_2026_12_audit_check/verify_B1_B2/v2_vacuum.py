import json, math, numpy as np
from v1_bulk import SETS, FP
out = {}
for k,d in SETS.items():
    gs = math.sqrt(d["g_s2"]); c2 = d["m_s"]**2/d["g_s2"]
    # U(Phi) = c2/2 Phi^2 + kappa/6 Phi^3 + lam/24 Phi^4 ; U'/Phi = c2 + kappa/2 Phi + lam/6 Phi^2
    U = lambda P: 0.5*c2*P**2 + d["kappa"]/6*P**3 + d["lam"]/24*P**4
    st = np.roots([d["lam"]/6, d["kappa"]/2, c2]) if d["lam"]!=0 else np.array([-2*c2/d["kappa"]])
    zc = np.roots([d["lam"]/24, d["kappa"]/6, 0.5*c2])
    r = {"lam": d["lam"], "stationary": [], "U_zero_crossings_Phi": [], "U_zero_crossings_s": []}
    for z in st:
        if abs(z.imag) < 1e-9:
            P = z.real; curv = c2 + d["kappa"]*P + d["lam"]/2*P*P
            r["stationary"].append({"Phi_MeV": P, "s_MeV": P/gs, "U_MeV4": U(P), "type": "min" if curv>0 else "max", "Mstar_MeV": 939-P})
    for z in zc:
        if abs(z.imag) < 1e-9:
            r["U_zero_crossings_Phi"].append(z.real); r["U_zero_crossings_s"].append(z.real/gs)
    out[k] = r
    print(k, json.dumps(r))
# NVG
MN=939.0; c2=FP["c2_MeV2"]; b3=FP["b3"]; b4=FP["b4"]; b6=FP["b6_MeV_minus2"]; gs=FP["g_s_ch"]
U = lambda P: 0.5*c2*P**2 + b3*MN*P**3/3 + 0.25*b4*P**4 + b6*P**6/6
st = np.roots([b6,0,b4,b3*MN,c2])
r = {"stationary": []}
for z in st:
    if abs(z.imag)<1e-7:
        P=z.real; curv = c2+2*b3*MN*P+3*b4*P*P+5*b6*P**4
        r["stationary"].append({"Phi_MeV":P,"s_MeV":P/gs,"U_MeV4":U(P),"type":"min" if curv>0 else "max"})
g = np.linspace(-6000,6000,2400001); g=g[np.abs(g)>1e-9]
q = U(g)/g**2
r["min_U_over_Phi2"] = float(q.min()); r["at_Phi"]=float(g[q.argmin()]); r["c2_half"]=c2/2
r["U_positive_everywhere_on_grid"] = bool((U(g)>0).all())
# b6 threshold: smallest b6 for which U>0 away from origin
def qmin(b6v):
    return float((0.5*c2 + b3*MN*g/3 + 0.25*b4*g**2 + b6v*g**4/6).min())
lo, hi = 1e-10, 1e-8
for _ in range(60):
    mid = math.sqrt(lo*hi)
    if qmin(mid) > 0: hi = mid
    else: lo = mid
r["b6_threshold_for_U_positive"] = hi; r["b6_used"]=b6; r["margin_ratio"]=b6/hi
# no-b6 quartic turnover on positive side
st4 = np.roots([b4,b3*MN,c2]); r["quartic_only_stationary_Phi"]=[float(z.real) for z in st4 if abs(z.imag)<1e-9]
# sextic/quadratic term ratio at 10 n0 (Phi=837.3)
P=837.3076; r["sextic_over_quadratic_at_10n0"] = (b6*P**6/6)/(0.5*c2*P**2)
out["NVG"]=r; print("NVG", json.dumps(r))
json.dump(out, open("v2_vacuum.json","w"), indent=1)
