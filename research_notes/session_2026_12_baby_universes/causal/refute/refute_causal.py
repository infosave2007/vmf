#!/usr/bin/env python3
"""Adversarial re-check of research_notes/.../causal/ (one process, writes only into causal/refute/).

Checks:
 1. BGG junction re-derived symbolically, small-gamma threshold, reduction to r_s = ell; gamma definition.
 2. Causal structure: sign of Rdot above threshold, flip radius, region of r_s crossing; Hayward f(r0) window.
 3. Hayward energy conditions from the Einstein tensor (sympy), SEC/DEC radii, cuscuton zone ratio.
 4. U_W''(0) for the quartic (Frontier 15 / Paper 2 main) and Migdal-Shifman (Paper 2 variant) potentials,
    hilltop roll in a de Sitter background with Hubble friction (ODE), e-folds before roll-off.
 5. FGG wall exponent arithmetic.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

OUT = Path(__file__).resolve().parent
RES: dict = {}


def save():
    (OUT / "refute_computed.json").write_text(json.dumps(RES, indent=2, ensure_ascii=False, default=str) + "\n",
                                              encoding="utf-8")


W0, LAM, HBARC, G = 859.0, 1.05, 197.3269804, 6.70883e-45
HBAR_MEV_S = 6.582119569e-22
MSUN_KM, L_P_M = 1.476625038, 1.616255e-35

# ---------------- 1. scales, gamma, junction ----------------
rho = LAM / 4 * W0**4
H = math.sqrt(8 * math.pi / 3 * G * rho)  # MeV = 1/ell
ell_km = HBARC / H * 1e-18
sigma = math.sqrt(2 * LAM) / 3 * W0**3
gamma = 2 * math.pi * G * sigma / H
RES["1_scales"] = {"rho_c_MeV4": rho, "ell_km": ell_km, "M_baby_gamma0_Msun": 0.5 * ell_km / MSUN_KM,
                   "M_crit_Hayward_Msun": 3 * math.sqrt(3) / 4 * ell_km / MSUN_KM,
                   "ratio": (0.5) / (3 * math.sqrt(3) / 4), "gamma": gamma,
                   "author_code_gamma_formula": "2 pi G_N sigma_wall / ell_inv  (ell_inv = 1/ell)  == 2 pi G sigma ell, hbar=c=1, dimensionless"}

R, M, l, k, Rd = sp.symbols("R M ell kappa Rdot", positive=True)
fD = 1 - R**2 / l**2
fS = 1 - 2 * M / R
# beta_D - beta_S = kappa R, beta_X^2 = f_X + Rdot^2  =>  solve linear system for beta_D, beta_S
bD, bS = sp.symbols("bD bS")
sol = sp.solve([bD - bS - k * R, bD**2 - bS**2 - (fD - fS)], [bD, bS], dict=True)[0]
g_ = sp.symbols("g", positive=True)
bD_expr = sp.simplify(sol[bD].subs(k, 2 * g_ / l))
bD_target = (2 * M - (R / l)**3 * l * (1 - 4 * g_**2) * l**0) / (4 * g_ * (R / l)**2)  # ell=1 form, M in ell units
chk_bD = sp.simplify(bD_expr.subs(l, 1) - (2 * M - R**3 * (1 - 4 * g_**2)) / (4 * g_ * R**2))
# small-gamma minimum of g(z)
z, d = sp.symbols("z delta")
gz = z**2 + (1 - z**3 * (1 - 4 * g_**2))**2 / (16 * g_**2 * z**4)
gd = sp.series(gz.subs(z, 1 + d), d, 0, 3).removeO()
dstar = sp.solve(sp.diff(gd, d), d)
gmin_ser = sp.series(sp.simplify(gd.subs(d, dstar[0])), g_, 0, 4).removeO()
Mc_ser = sp.series(sp.Rational(1, 2) * gmin_ser**sp.Rational(-3, 2), g_, 0, 4).removeO()
RES["1_junction"] = {
    "beta_D_matches_target_formula": bool(chk_bD == 0),
    "beta_D_solved": str(sp.simplify(sol[bD])),
    "g_min_series": str(sp.expand(gmin_ser)),
    "M_tilde_c_series": str(sp.expand(Mc_ser)),
    "M_tilde_c_at_gamma_QCD_minus_half": -(2.0 / 3.0) * gamma**2,
    "reduction": "M~_c -> 1/2 <=> 2GM/c^2 = ell, i.e. r_s = ell (gamma->0); O(gamma^2)=1e-38 correction",
}
save()

# ---------------- 2. causal structure ----------------
rows = []
with mp.workdps(60):
    gq = mp.mpf(gamma)
    for Ms in (2.0, 10.0, 1e6):
        Mt = mp.mpf(Ms * MSUN_KM / ell_km)
        bDf = lambda x: (2 * Mt - x**3 * (1 - 4 * gq**2)) / (4 * gq * x**2)
        bSf = lambda x: (2 * Mt - x**3 * (1 + 4 * gq**2)) / (4 * gq * x**2)
        xd2 = lambda x: x**2 + bDf(x)**2 - 1
        # global minimum of Rdot^2 over x in (0, inf): scan log grid then refine
        xs = [mp.mpf(10) ** (mp.mpf(e) / 50) for e in range(-300, 400)]
        vals = [xd2(x) for x in xs]
        i = int(np.argmin([float(v) for v in vals]))
        a_, b_ = xs[max(i - 1, 0)], xs[min(i + 1, len(xs) - 1)]
        for _ in range(400):  # ternary search for the minimum
            m1, m2 = a_ + (b_ - a_) / 3, b_ - (b_ - a_) / 3
            if xd2(m1) < xd2(m2):
                b_ = m2
            else:
                a_ = m1
        xm = (a_ + b_) / 2
        x0 = (2 * Mt / (1 + 4 * gq**2)) ** (mp.mpf(1) / 3)
        rs = 2 * Mt
        rows.append({"M_Msun": Ms, "min_Rdot2": float(xd2(xm)), "x_at_min": float(xm),
                     "Rdot_never_zero": bool(xd2(xm) > 0),
                     "eps_out_flip_km": float(x0) * ell_km, "r_s_km": float(rs) * ell_km,
                     "flip_inside_r_s": bool(x0 < rs),
                     "sign_beta_S_at_r_s": int(mp.sign(bSf(rs))),
                     "sign_beta_D_at_r_s": int(mp.sign(bDf(rs)))})
# Hayward value at the Frontier-15 pinch sphere: f_H(r0) = 1 - r0^2/(2 ell^2) exactly
r, Mm, L = sp.symbols("r M ell", positive=True)
fH = 1 - 2 * Mm * r**2 / (r**3 + 2 * Mm * L**2)
r0 = (2 * Mm * L**2) ** sp.Rational(1, 3)
fH_r0 = sp.simplify(fH.subs(r, r0))
Mt_window_hi = math.sqrt(2.0)
RES["2_causal"] = {
    "rows": rows,
    "argument": ("Above threshold Rdot^2>0 for all R, so R is monotonic; the expanding branch has dR/dtau>0 at R<r_s. "
                 "In Schwarzschild r decreases along every future causal curve in region II, so a wall with dR/dtau>0 at "
                 "R<r_s can only be in region IV (white hole). This uses no eps sign convention. beta_S<0 at R=r_s => "
                 "the wall enters region III. The only collapse-compatible branch is the time reverse (dR/dtau<0, region II), "
                 "which is a deflating bubble ending on the future singularity, not a baby."),
    "f_Hayward_at_r0_exact": str(fH_r0),
    "r0_trapped_iff_M_tilde_gt": "sqrt(2)",
    "window_upper_Msun": Mt_window_hi * ell_km / MSUN_KM,
    "window_lower_Msun": 3 * math.sqrt(3) / 4 * ell_km / MSUN_KM,
}
save()

# ---------------- 3. Hayward energy conditions ----------------
t, th, ph = sp.symbols("t theta phi")
co = (t, r, th, ph)
f = sp.Function("f")(r)
gmet = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(th)**2)
gi = gmet.inv()
Gam = [[[sum(gi[a, e] * (sp.diff(gmet[e, b], co[c]) + sp.diff(gmet[e, c], co[b]) - sp.diff(gmet[b, c], co[e]))
             for e in range(4)) / 2 for c in range(4)] for b in range(4)] for a in range(4)]
Ric = sp.zeros(4)
for b in range(4):
    for c in range(4):
        Ric[b, c] = sp.simplify(sum(sp.diff(Gam[a][b][c], co[a]) - sp.diff(Gam[a][b][a], co[c])
                                    + sum(Gam[a][a][e] * Gam[e][b][c] - Gam[a][c][e] * Gam[e][b][a] for e in range(4))
                                    for a in range(4)))
Rs = sp.simplify(sum(gi[a, b] * Ric[a, b] for a in range(4) for b in range(4)))
Gm = sp.simplify(gi * (Ric - Rs * gmet / 2))
fh = 1 - 2 * Mm * r**2 / (r**3 + 2 * Mm * L**2)
eps = sp.simplify((-Gm[0, 0] / (8 * sp.pi)).subs(f, fh).doit())
pr = sp.simplify((Gm[1, 1] / (8 * sp.pi)).subs(f, fh).doit())
pt = sp.simplify((Gm[2, 2] / (8 * sp.pi)).subs(f, fh).doit())
NECr = sp.simplify(eps + pr)
NECt = sp.factor(sp.simplify(eps + pt))
SEC = sp.factor(sp.simplify(eps + pr + 2 * pt))
DEC_t = sp.factor(sp.simplify(eps - pt))  # need eps >= |pt|; eps+pt>=0 already
rDEC = sp.solve(sp.Eq(sp.numer(DEC_t), 0), r)
rSEC = sp.solve(sp.Eq(sp.numer(SEC), 0), r)
RES["3_energy_conditions"] = {
    "eps": str(sp.factor(eps)), "p_r": str(sp.factor(pr)), "p_t": str(sp.factor(pt)),
    "eps_at_r0_equals_3_over_8pi_ell2": bool(sp.simplify(sp.limit(eps, r, 0) - 3 / (8 * sp.pi * L**2)) == 0),
    "eps_plus_p_r": str(NECr), "eps_plus_p_t": str(NECt), "eps_plus_pr_plus_2pt": str(SEC),
    "eps_minus_p_t": str(DEC_t),
    "SEC_zero_radius": [str(x) for x in rSEC], "DEC_zero_radius": [str(x) for x in rDEC],
    "inside_horizon_note": "T^t_t = T^r_r (eps+p_r=0) so the (t,r) block is boost invariant; conditions unchanged where f<0",
}
# cuscuton zone ratio max over M >= M_crit (ell=1)
qn = math.sqrt(2) - 1
worst = 0
for Mt in np.concatenate([np.linspace(3 * math.sqrt(3) / 4 * (1 + 1e-10), 5, 3000), np.logspace(np.log10(5), 8, 500)]):
    roots = np.roots([1, -2 * Mt, 0, 2 * Mt])
    rr = sorted(x.real for x in roots if abs(x.imag) < 1e-6 and x.real > 0)
    worst = max(worst, (2 * Mt * qn) ** (1 / 3) / rr[-1])
RES["3_energy_conditions"]["max_r_cuscNEC_over_r_plus"] = worst
RES["3_energy_conditions"]["cuscuton_alone"] = "T_kk = L_X (k.dPsi)^2 < 0 for every null k wherever dPsi != 0: the cuscuton sector alone violates NEC everywhere it is active; only the matter+cuscuton total is confined to rho>rho_c/2."
save()

# ---------------- 4. hilltop / tachyon ----------------
Wsym = sp.symbols("W", positive=True)
U4 = LAM / 4 * (Wsym**2 - W0**2) ** 2
Evac = (math.sqrt(2 * LAM) * W0) ** 2 * W0**2 / 16  # Paper 2 MS variant matched to m_W
UMS = Evac * ((Wsym / W0) ** 4 * (sp.log(Wsym**4 / W0**4) - 1) + 1)
U4pp0 = float(sp.diff(U4, Wsym, 2).subs(Wsym, 0))
UMSpp0 = sp.limit(sp.diff(UMS, Wsym, 2), Wsym, 0)
m_t = math.sqrt(-U4pp0)
s_grow = (-3 * H + math.sqrt(9 * H * H + 4 * m_t * m_t)) / 2


def roll(Uprime, Hh, Wi, Wend):
    """phi'' + 3H phi' = -U'(phi) in units of 1/H; variables u=ln W, v = Wdot/(W H)."""
    def rhs(tt, y):
        u, v = y
        Wv = math.exp(u)
        return [v, -3 * v - Uprime(Wv) / (Wv * Hh * Hh) - v * v]
    ev = lambda tt, y: y[1] - 1.0e4  # roll rate Wdot/W reaches 1e4 H: rest of the roll takes < 1e-3 e-folds
    ev.terminal = True
    s = solve_ivp(rhs, (0, 1e6), [math.log(Wi), 0.0], method="Radau", events=ev, rtol=1e-10, atol=1e-12)
    return float(s.t_events[0][0]) if len(s.t_events[0]) else None


U4p = lambda W: LAM * W * (W * W - W0 * W0)
rows4 = {}
Hq = H
for lab, Wi in (("seed_H_over_2pi", Hq / (2 * math.pi)), ("seed_m_tach_over_2pi", m_t / (2 * math.pi))):
    N = math.log(W0 / 2 / Wi) * Hq / s_grow  # linear tachyonic regime valid up to W ~ W0/2
    rows4[lab] = {"efolds": N, "time_s": N / Hq * HBAR_MEV_S, "log_factor": math.log(W0 / 2 / Wi)}
H_MS = math.sqrt(8 * math.pi / 3 * G * Evac)
UMSp = lambda W: 16 * Evac * W**3 * math.log(W / W0) / W0**4
rowsMS = {}
for lab, Wi in (("seed_H_over_2pi", H_MS / (2 * math.pi)),):
    N = roll(UMSp, H_MS, Wi, W0 / 2)
    rowsMS[lab] = {"efolds": N, "time_s": N / H_MS * HBAR_MEV_S}
ell_MS = HBARC / H_MS * 1e-18
RES["4_hilltop"] = {
    "quartic_U_pp_0_MeV2": U4pp0, "m_tach_MeV": m_t, "growth_rate_with_Hubble_friction_MeV": s_grow,
    "H_core_MeV": Hq, "m_over_H": m_t / Hq,
    "quartic_roll_to_W0_over_2": rows4,
    "target_numbers": {"t_roll_s": 3.4057613057131495e-23, "efolds": 4.637e-18},
    "static_dS_core_lifetime_s": 1 / s_grow * HBAR_MEV_S,
    "kink_check": "U(0)=rho_c>0, U(W0)=0: first integral W'^2/2 - U = const cannot vanish at both ends -> no static kink 0->W0; sigma=int sqrt(2U) is half the Z2 kink (-W0 -> +W0) tension whose centre is W=0",
    "Paper2_MS_variant": {"E_vac_MeV4": Evac, "E_vac_quarter_MeV": Evac**0.25, "U_pp_0": str(UMSpp0),
                          "W0_is_max": "U_MS'(W)=16E W^3 ln(W/W0)/W0^4 <0 on (0,W0)",
                          "rho_c_MS_over_quartic": Evac / rho, "ell_MS_km": ell_MS,
                          "M_baby_MS_Msun": 0.5 * ell_MS / MSUN_KM,
                          "M_crit_Hayward_MS_Msun": 3 * math.sqrt(3) / 4 * ell_MS / MSUN_KM,
                          "roll": rowsMS},
}
save()

# ---------------- 5. FGG arithmetic ----------------
ell2G = (ell_km * 1e3 / L_P_M) ** 2
Bmax = 8 * math.pi / 3 * gamma**2 * ell2G
RES["5_fgg"] = {"B_wall_max": Bmax, "log10_rate_wall": -Bmax / math.log(10), "S_dS": math.pi * ell2G,
                "log10_rate_SdS": -math.pi * ell2G / math.log(10),
                "B_wall_at_M_0p149": 8 * math.pi / 3 * gamma**2 * (2 * 0.1) ** (2 / 3) * ell2G}
save()
print(json.dumps(RES, indent=1, default=str))
