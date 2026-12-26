"""A5: own DESI DR2 and supernova chi2 at the recorded best points; own E(z), r_d from the published fitting formula
(DESI DR2 paper form, from memory), no CLASS, no author likelihood. Also H0, S8, age and a trial-factor table."""
import json, math, os, csv
import numpy as np
from scipy.stats import chi2 as C2, norm
from scipy.integrate import cumulative_simpson
from v2_newton import Late
S = os.environ["SCRATCH"] + "/data/"; CC = "/home/user/infosave2007/cuscuton-cycles/verification/data/"
rec = json.load(open(CC + "v9_class_posteriors.json"))["posteriors"]
z = np.load(S + "planck2018_plik_lite_lensing_desi_dr2.npz")
SN = {}
def add(n, zc, zh, mu, ic): SN[n] = (zc, zh, mu, ic)
L = [l.split() for l in open(S + "PantheonPlus/Pantheon+SH0ES.dat")]; h = L[0]; g = lambda n: np.array([float(r[h.index(n)]) for r in L[1:]])
cov = np.loadtxt(S + "PantheonPlus/Pantheon+SH0ES_STAT+SYS.cov"); n = int(cov[0]); cov = cov[1:].reshape(n, n); u = g("zHD") > .01
add("pantheonplus", g("zHD")[u], g("zHEL")[u], g("m_b_corr")[u], np.linalg.inv(cov[u][:, u]))
def rd(p): 
    R = list(csv.DictReader(open(p))); return lambda n: np.array([float(r[n]) for r in R])
g = rd(S + "DESY5/DES-SN5YR_HD.csv"); c = np.loadtxt(S + "DESY5/covsys_000.txt"); n = int(c[0]); add("desy5", g("zHD"), g("zHEL"), g("MU"), np.linalg.inv(c[1:].reshape(n, n) + np.diag(g("MUERR_FINAL")**2)))
g = rd(S + "DES-Dovekie/DES-Dovekie_HD.csv"); up = np.load(S + "DES-Dovekie/covtot_inv_000.npz")["cov"].astype(float); n = len(g("zHD")); I = np.zeros((n, n)); I[np.triu_indices(n)] = up; I = I + I.T - np.diag(np.diag(I)); add("dovekie", g("zHD"), g("zHEL"), g("MU"), I)
R = np.array([[float(q) for q in l.split()[1:6]] for l in open(S + "Union3/lcparam_full.txt") if l.strip() and l[0] != "#"]); c = np.loadtxt(S + "Union3/mag_covmat.txt"); n = int(c[0]); add("union3", R[:, 0], R[:, 1], R[:, 3], np.linalg.inv(c[1:].reshape(n, n)))
rows = {}
for r in rec:
    b = r["best"]; om, hh = b["Omega_m"], b["h"]; wnu = .06 / 93.14
    N = np.linspace(-math.log(4.), 0, 2001); orr = 2.473e-5 / hh**2 * (1 + 2.0328 * .22711)      # massless part; the massive species counts as matter today
    if r["model"] == "lcdm": x = om * np.exp(-3 * N) + orr * np.exp(-4 * N); x += 1 - x[-1]
    else:
        l = Late(om, hh, b["c_de"], b["x_s_over_x0"], r["delta0"], 4.183e-5); x = np.array([l.at(q, l.sol(q), l.lv)["H"]**2 for q in N])
    zz = np.exp(-N) - 1; zs = zz[::-1]; hi = 1 / np.sqrt(x[::-1])
    zu = np.linspace(0, 3, 6001); D = 2997.92458 / hh * cumulative_simpson(np.interp(zu, zs, hi), x=zu, initial=0)
    om_bc = b["omega_b"] + b["omega_c"]; rdr = 147.05 * (b["omega_b"] / .02236)**-.13 * (om_bc / .1432)**-.23
    pr = []
    for q, k in zip(z["desi_z"], z["desi_qty"]):
        dm, dh = np.interp(q, zu, D), 2997.92458 / hh * np.interp(q, zs, hi); pr.append({"DM_over_rs": dm, "DH_over_rs": dh, "DV_over_rs": (q * dm * dm * dh)**(1 / 3)}[str(k)] / rdr)
    d = np.array(pr) - z["desi_val"]; out = {"desi_dr2": float(d @ np.linalg.inv(z["desi_cov"]) @ d)}
    for nme, (zc, zh, mu, ic) in SN.items():
        e = 5 * np.log10((1 + zh) * np.interp(zc, zu, D)) - mu; o = np.ones(len(e)); out[nme] = float(e @ ic @ e - (o @ ic @ e)**2 / (o @ ic @ o))
    rows[(r["data"], r["delta0"])] = out
    p = r["posterior"]["h"]; out["H0_sigma"] = (73.04 - 100 * p["mean"]) / math.hypot(1.04, 100 * p["sd"])
builder = json.load(open("../H4_audit_v5_v9/a5_like_main.json")); res = []
for r in builder:
    k = (r["data"], r["delta0"])
    if r["model"] == "lcdm": continue
    me, m0 = rows[k], rows[(r["data"], None)]; b0 = next(q for q in builder if q["data"] == r["data"] and q["model"] == "lcdm")
    e = {"data": r["data"], "delta0": r["delta0"], "H0_sigma": me["H0_sigma"], "H0_sigma_lcdm": m0["H0_sigma"]}
    for bl in ("desi_dr2", r["data"].replace("planck_desi", "").strip("_")):
        if bl: e[bl] = {"own_delta": me[bl] - m0[bl], "CLASS_delta": r["all_blocks"][bl] - b0["all_blocks"][bl]}
    res.append(e); print(json.dumps(e))
sig = json.load(open(CC + "v9_significance.json"))["significance"]; tr = []
for s in sig:
    q = s["max_over_delta0"]; tr.append({"data": s["data"], "sigma": q["sigma_toys"], **{f"after_{n}": float(norm.isf(min(1, n * q["p_toys"]) / 2)) for n in (2, 5, 10)}}); print(tr[-1])
json.dump({"blocks": res, "trials": tr, "note": "2 = weak or strong region of x_s; 5 and 10 add the choice of the supernova sample, which is not a search because every row is published"}, open("v5_background_chi2.json", "w"), indent=1)
