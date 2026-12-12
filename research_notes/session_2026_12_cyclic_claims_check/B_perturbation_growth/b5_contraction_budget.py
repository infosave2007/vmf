#!/usr/bin/env python3
"""B5: e-folds of contraction for w = 10, 50 and what the repo's bounce needs.

(a) arithmetic of the external text: N_a = 2 ln(H_b/H_0) / (3(1+w)).
(b) repo model of task K/H (Hayward tower, closed FLRW): the bounce happens only when the curvature radius equals l
    (l^2 H^2 = x/(1+x) - l^2/a^2), so the curvature radius must shrink from R_K0 = c/(H_0 sqrt|Omega_K|) to l:
    N_needed = ln(R_K0/l), whatever the matter is.  With N_a e-folds only, the curvature term at H = c/l is (l/R)^2.
    The remaining e-folds would have to be spent at saturated H with the density growing as a^(-3(1+w)).
(c) expansion e-folds from the bounce to today for the two bounce models of the repo (inputs of task H),
    and the paper's own illustrative numbers (read from the fetched text of arXiv:1904.08022, see report).
(d) relation between the relative curvature inhomogeneity of a closed slice and zeta for the S^3 harmonic n (sympy check
    of the linearised conformal formula): delta R / R = (2/3)(n^2 - 4) zeta.
"""
import json, math
from pathlib import Path
import sympy as sp

c = 299792458.0; Mpc = 3.0856775814913673e22; ell = 2201.7
H0 = 67.4e3 / Mpc; Hb = c / ell
L = math.log(Hb / H0)
out = {"ln(H_b/H_0)": L, "log10(H_b/H_0)": L / math.log(10)}
lP = 1.616255e-35
log10_x_planck = math.log10((8 * math.pi / 3) * (ell / lP) ** 2)
out["log10 rho_Planck/rho_c"] = log10_x_planck
rows = []
for OmK in (-0.0005, -0.002, -0.01):
    RK0 = c / (H0 * math.sqrt(abs(OmK)))
    Nneed = math.log(RK0 / ell)
    r = {"Omega_K": OmK, "R_K0_m": RK0, "N_needed = ln(R_K0/l)": Nneed, "cases": []}
    for wv in (1 / 3, 1.0, 10.0, 50.0):
        Na = 2 * L / (3 * (1 + wv))
        R_at_Hb = RK0 * math.exp(-Na)
        Nrest = Nneed - Na
        r["cases"].append({"w": wv, "N_a (H_0 -> c/l, GR, constant w)": Na, "curvature radius at H = c/l, m": R_at_Hb,
                           "curvature term (l/R)^2 at H = c/l": (ell / R_at_Hb) ** 2,
                           "e-folds still missing to reach a = l": Nrest,
                           "log10 of density growth x_b needed in the saturated phase = 3(1+w) N_rest / ln 10": 3 * (1 + wv) * Nrest / math.log(10),
                           "exceeds Planck density": bool(3 * (1 + wv) * Nrest / math.log(10) > log10_x_planck)})
    rows.append(r)
out["hayward_closed_bounce_budget"] = rows
# (c) expansion e-folds bounce -> today
T0 = 2.7255; g_s0 = 3.909; kB_eV = 8.617333262e-5
def Nexp(Tb_MeV, g_s_b):
    return math.log(Tb_MeV * 1e6 / (kB_eV * T0) * (g_s_b / g_s0) ** (1 / 3))
out["N_exp bounce->today"] = {
    "Hayward closed bounce (a_b = l): ln(a0/a_b)": {str(r["Omega_K"]): r["N_needed = ln(R_K0/l)"] for r in rows},
    "bounce at T ~ 300 MeV (cuscuton branch of the ring note), g_s = 61.75": Nexp(300.0, 61.75),
    "paper example (arXiv:1904.08022 text): f ~ e^60 from T ~ 1e15 GeV to today, plus e^10 future": 70.0}
out["Delta_N = N_exp - N_a"] = {f"w={wv:g}": {"N_a": 2 * L / (3 * (1 + wv)), "N_exp(300 MeV)": Nexp(300.0, 61.75),
                                              "Delta_N": Nexp(300.0, 61.75) - 2 * L / (3 * (1 + wv)),
                                              "volume dilution e^(-3 Delta_N), log10": -3 * (Nexp(300.0, 61.75) - 2 * L / (3 * (1 + wv))) / math.log(10)} for wv in (1 / 3, 1.0, 10.0, 50.0)}
# (d) conformal formula on S^3 (radius 1): g~ = e^{2 zeta} g, R~ = e^{-2 zeta}(R - 4 lap zeta - 2 |grad zeta|^2); lap Y_n = -(n^2-1) Y_n; R = 6
n, z = sp.symbols("n zeta")
dR_over_R = sp.simplify((-2 * z * 6 + 4 * (n ** 2 - 1) * z) / 6 / z)
out["delta R / (R zeta) on S^3 harmonic n"] = str(sp.factor(dR_over_R))
out["delta R / R for n = 3, zeta = 4.6e-5 (sqrt(A_s), A_s = 2.1e-9 from memory)"] = float(dR_over_R.subs(n, 3)) * 4.6e-5
# thresholds on the relative curvature inhomogeneity beta from the two-stage runs (coefficients measured in b4_numeric_switch_ext.json)
try:
    sw = json.loads(Path("b4_numeric_switch_ext.json").read_text())["runs"]
    coef = {}
    for r in sw:
        if r.get("prof") == "V1" and r.get("stage2_status") == "done" and r["Nc"] == 128:
            coef.setdefault("%.4g" % r["w_contraction"], {})["%g" % r["x_b"]] = r["qdev_end/(amp x_b^(1/4))"]
    out["V1 coefficient qdev_end/(beta x_b^(1/4)) by w of contraction"] = coef
    thr = {}
    for wk, d in coef.items():
        cc = d[max(d, key=lambda k: float(k))]
        thr[wk] = {"coefficient at largest x_b run": cc, "beta threshold (1.2/(c x_b^(1/4))) for x_b = 1.37e45": 1.2 / (cc * 1.373e45 ** 0.25),
                   "for x_b = 5.49e47": 1.2 / (cc * 5.492e47 ** 0.25)}
    out["beta thresholds, extrapolated with x_b^(1/4)"] = thr
except Exception as ex:      # noqa
    out["beta thresholds"] = f"not available: {ex}"
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
