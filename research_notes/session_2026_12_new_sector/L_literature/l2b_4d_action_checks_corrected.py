#!/usr/bin/env python3
"""Task L, check 2b (COMPUTED_HERE, exploratory, written after l2).

Correction of block B3 of l2_4d_action_checks.py: there the background value T0 of the rational terms was not
subtracted and Z1 was kept fixed, so the 'additivity'/'parallelogram' numbers for n = 4, 5 on the FLRW point were
meaningless.  Here the expansion  T(eps p) = T0 + eps L(p) + eps^2 Q(p) + ...  is tested properly with
p = (W1, Z1, R1) taken jointly:
   A(p) = [T(eps p) - T(-eps p)]/(2 eps)      -> must be additive in p if the density is analytic,
   S(p) = [T(eps p) + T(-eps p) - 2 T0]/(2 eps^2) -> must satisfy the parallelogram law.
Also:
  C. maximally symmetric point (Wbar = Zbar = 0, Rbar != 0): order of the rational terms of Z_(3,4,5);
  D. the lift of arXiv:2602.16773 (eq. labels eq:ILift, eq:JLift, eq:PsiLift, eq:RLift): validation on spherical data,
     behaviour of the lifted psi near a flat point, and of the order-l^2 part of the Hayward Lagrangian
     (H2 = -2 psi^2, H3 = 8 psi, H4 = -2 psi ln psi; Sec. 4.1 of that paper expanded to first order in l^2).
"""
import json

import numpy as np

import l2_4d_action_checks as m  # same directory; reuses the typed-in densities (re-runs its checks on import)

rng = np.random.default_rng(7)
g, gi = m.g, m.gi
out = {}


def pert(rng):
    return (m.weyl_from_random(rng), m.traceless_sym(rng), rng.normal())


def add(p, q, s=1.0):
    return tuple(a + s * b for a, b in zip(p, q))


def T(n, bg, p, eps):
    Wb, Zb, Rb = bg
    return m.Zn_parts(n, Wb + eps * p[0], Zb + eps * p[1], Rb + eps * p[2])[1]


# ---------------- B3 corrected: FLRW-like point
z = 0.8
ZbF = z * (g + 4 * np.outer([1.0, 0, 0, 0], [1.0, 0, 0, 0]))
bgF = (np.zeros((4, 4, 4, 4)), ZbF, 1.3)
pa, pb = pert(rng), pert(rng)
I = m.invariants(pa[0], ZbF)
Z2, Z3, Z4 = I["Z2"], I["Z3"], I["Z4"]
# analytic background values of the rational parts on FLRW (limit W -> 0 along a generic direction, derived here):
T0_expected = {3: 0.0, 4: 0.0,
               5: (-Z3 / (2 * Z2)) * (19 / 6 * Z2 ** 2 - 6 * Z4)}
res = {}
for n in (3, 4, 5):
    rows = []
    for eps in (1e-2, 1e-3, 1e-4):
        # T0 from the symmetric combination along two directions (Richardson in eps^2)
        def sym(p, e):
            return 0.5 * (T(n, bgF, p, e) + T(n, bgF, p, -e))
        T0a = (4 * sym(pa, eps / 2) - sym(pa, eps)) / 3
        T0b = (4 * sym(pb, eps / 2) - sym(pb, eps)) / 3
        A = lambda p: (T(n, bgF, p, eps) - T(n, bgF, p, -eps)) / (2 * eps)
        S = lambda p, T0: (T(n, bgF, p, eps) + T(n, bgF, p, -eps) - 2 * T0) / (2 * eps ** 2)
        pab, pamb = add(pa, pb), add(pa, pb, -1.0)
        rows.append({"eps": eps, "T0_dir_a": float(T0a), "T0_dir_b": float(T0b), "T0_expected": float(T0_expected[n]),
                     "A(a)": float(A(pa)), "A(b)": float(A(pb)), "A(a+b)": float(A(pab)),
                     "A_additivity_defect": float(A(pab) - A(pa) - A(pb)),
                     "S(a)": float(S(pa, T0a)), "S(b)": float(S(pb, T0a)),
                     "S_parallelogram_defect": float(S(pab, T0a) + S(pamb, T0a) - 2 * S(pa, T0a) - 2 * S(pb, T0a))})
    res[n] = rows
out["B3c_FLRW_point"] = res

# special direction: Weyl perturbation of Petrov type N (single plane wave), for which W1^2 = W1^3 = 0
k = np.array([1.0, 1.0, 0, 0])  # null covector (lower index), k.k = 0
e1 = np.zeros((4, 4)); e1[2, 2] = 1; e1[3, 3] = -1  # plus polarization
# linearized Riemann of h_ab = e_ab exp(i k x): R_abcd ~ k_[a e_b][c k_d] (already Weyl since e is TT)
RN = (np.einsum("a,bc,d->abcd", k, e1, k) - np.einsum("b,ac,d->abcd", k, e1, k)
      - np.einsum("a,bd,c->abcd", k, e1, k) + np.einsum("b,ad,c->abcd", k, e1, k))
WN = m.weyl_part(RN)
IN = m.invariants(WN, ZbF)
out["B3c_typeN"] = {"max|W_N - Riem_N|": float(np.abs(WN - RN).max()), "W2": float(IN["W2"]), "W3": float(IN["W3"]),
                    "WZZ": float(IN["WZZ"])}
rows = {}
for n in (3, 4, 5):
    r_ = {}
    for delta in (1.0, 1e-1, 1e-2, 1e-3, 0.0):
        p = (WN + delta * pa[0], pb[1], 0.3)
        eps = 1e-4
        with np.errstate(all="ignore"):
            r_[f"delta={delta}"] = float(T(n, bgF, p, eps))
    rows[n] = r_
out["B3c_FLRW_point_near_typeN_direction_T(eps=1e-4)"] = rows

# ---------------- C. maximally symmetric point
bgM = (np.zeros((4, 4, 4, 4)), np.zeros((4, 4)), 0.9)
rows = {}
for n in (3, 4, 5):
    rows[n] = {str(eps): float(T(n, bgM, pa, eps) / eps ** 3) for eps in (1e-2, 1e-3, 1e-4)}
    rows[n]["additivity_defect_of_T/eps^3 (a,b), eps=1e-3"] = float(
        (T(n, bgM, add(pa, pb), 1e-3) - T(n, bgM, pa, 1e-3) - T(n, bgM, pb, 1e-3)) / 1e-9)
out["C_maximally_symmetric_point_T_over_eps^3"] = rows

# ---------------- D. lift of arXiv:2602.16773


def lifts(W, Z, R):
    I = m.invariants(W, Z)
    W2, W3, WZZ, Z2, Z3 = I["W2"], I["W3"], I["WZZ"], I["Z2"], I["Z3"]
    IR2C = -WZZ  # R^{mu nu} R^{rho sigma} C_{rho mu nu sigma}
    den = W2 * IR2C + 2 * Z2 * W3
    H = -R / 6 + W3 / W2
    Tt = R ** 2 / 72 + Z2 / 6 - R * W3 / (6 * W2) + 0.5 * (W3 / W2) ** 2 + W2 * IR2C / (12 * W3)
    P = R / 12 + W3 / W2 - Z3 * W3 / den
    K = (R * W2 * IR2C / 6 + R * Z2 * W3 / 3 + 4 * Z2 * W3 ** 2 / W2 + 2 * Z3 * W3 + 2 * W3 * IR2C) / den
    return P, H, Tt, K


val = []
for trial in range(4):
    psi, R2d = rng.normal(size=2)
    M = rng.normal(size=(2, 2)); M = M + M.T
    W, Z, R, eta_, tau_ = m.spherical_data(psi, R2d, M)
    P, H, Tt, K = lifts(W, Z, R)
    val.append({"P-psi": float(P - psi), "H-eta": float(H - eta_), "T-tau": float(Tt - tau_), "K-R2d": float(K - R2d),
                "GR check 2P-4H+K-R": float(2 * P - 4 * H + K - R)})
out["D_lift_validation_spherical"] = val


def L2_hayward(W, Z, R):
    """order l^2 of the Hayward Lagrangian of arXiv:2602.16773 (H2=-2 psi^2, H3 = 8 psi, H4 = -2 psi ln psi)."""
    P, H, Tt, K = lifts(W, Z, R)
    lnP = np.log(abs(P))
    return -2 * P ** 2 - 8 * P * H - 2 * P * lnP * K - 2 * (lnP + 1) * 2 * (H ** 2 - Tt), P, (-2 * P * K - 4 * (H ** 2 - Tt))


flat = (np.zeros((4, 4, 4, 4)), np.zeros((4, 4)), 0.0)
rows = []
for eps in (1e-2, 1e-3, 1e-4, 1e-5):
    Pa = lifts(*[b + eps * q for b, q in zip(flat, pa)])[0]
    Pb = lifts(*[b + eps * q for b, q in zip(flat, pb)])[0]
    Pab = lifts(*[b + eps * q for b, q in zip(flat, add(pa, pb))])[0]
    La, _, GBa = L2_hayward(*[b + eps * q for b, q in zip(flat, pa)])
    rows.append({"eps": eps, "P(a)/eps": float(Pa / eps), "P(b)/eps": float(Pb / eps), "P(a+b)/eps": float(Pab / eps),
                 "P_additivity_defect/eps": float((Pab - Pa - Pb) / eps),
                 "L2(a)/eps^2": float(La / eps ** 2), "coefficient_of_lnP (=-2PK-4(H^2-T))/eps^2": float(GBa / eps ** 2)})
out["D_flat_point_lifted_psi_and_L2"] = rows
# Gauss-Bonnet density at the same perturbation, to compare with the coefficient of ln P:  GB = W2 - 2 Z2 + R^2/6
I = m.invariants(pa[0], pa[1])
out["D_GB_over_2_for_direction_a (per eps^2)"] = float((I["W2"] - 2 * I["Z2"] + pa[2] ** 2 / 6) / 2)

with open(__file__.replace(".py", ".json"), "w") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps(out, indent=1))
