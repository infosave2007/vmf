#!/usr/bin/env python3
"""Task L, check 2 (COMPUTED_HERE, written AFTER declared.json and after reading the papers; exploratory, not part of
the declared decision rules except Q1b/Q1c 'by inspection').

Pointwise (algebraic) evaluation of the covariant 4D densities Z_(3), Z_(4), Z_(5) of arXiv:2509.19016
(eq. labels eq:z3, eq:z4, eq:z5) in an orthonormal frame, eta = diag(-1,1,1,1).

 A. Validation: on spherical data [eq:weyldec, eq:riccidec, eq:scaldec] the 4D densities must give the 2D expressions
    eq:z3horn, eq:z4horn, eq:z5horn (and therefore G's L_n, see l1_compare_2d.py).
 B. What the rational terms do outside spherical symmetry, at a point, for algebraic curvature perturbations
    (any algebraic Weyl + traceless Ricci perturbation at a point is realized by some metric perturbation,
    e.g. h_ab = -(1/3) dRiem_acbd x^c x^d in normal coordinates):
    B1 Schwarzschild-like point (Zbar = 0, Wbar type D): scaling with eps and additivity of the leading term;
    B2 Hayward-like point (single-function static: Zbar = Theta(sigma - gamma), numerator and denominator vanish):
       limit eps -> 0 of the rational term along different directions;
    B3 FLRW-like point (Wbar = 0, Zbar = z(delta + 4 u u)): order and additivity of the leading terms for n = 3, 4, 5.
Nothing here is a quadratic action; it is a test of whether the Lagrangian density is analytic at the background.
"""
import json

import numpy as np

rng = np.random.default_rng(20261211)
g = np.diag([-1.0, 1.0, 1.0, 1.0])
gi = np.linalg.inv(g)
LD = np.longdouble


def weyl_from_random(rng):
    A = rng.normal(size=(4, 4, 4, 4))
    Rm = A - A.transpose(1, 0, 2, 3) - A.transpose(0, 1, 3, 2) + A.transpose(1, 0, 3, 2)
    Rm = Rm + Rm.transpose(2, 3, 0, 1)
    # remove totally antisymmetric part
    import itertools
    anti = np.zeros_like(Rm)
    for perm in itertools.permutations(range(4)):
        sign = np.linalg.det(np.eye(4)[list(perm)])
        anti += sign * Rm.transpose(perm)
    Rm = Rm - anti / 24.0
    return weyl_part(Rm)


def weyl_part(Rm):
    Ric = np.einsum("ac,abcd->bd", gi, Rm)
    Rs = np.einsum("bd,bd->", gi, Ric)
    C = (Rm - 0.5 * (np.einsum("ac,bd->abcd", g, Ric) - np.einsum("ad,bc->abcd", g, Ric)
                     - np.einsum("bc,ad->abcd", g, Ric) + np.einsum("bd,ac->abcd", g, Ric))
         + Rs / 6.0 * (np.einsum("ac,bd->abcd", g, g) - np.einsum("ad,bc->abcd", g, g)))
    return C


def traceless_sym(rng):
    S = rng.normal(size=(4, 4))
    S = S + S.T
    return S - np.einsum("ab,ab->", gi, S) / 4.0 * g


def invariants(W, Z):
    """W_abcd, Z_ab with lower indices."""
    Wm = np.einsum("abef,ec,fd->abcd", W, gi, gi)  # W_ab^cd
    Zm = np.einsum("ac,cb->ab", gi, Z)  # Z^a_b
    Zu = np.einsum("ac,bd,cd->ab", gi, gi, Z)  # Z^ab
    W2 = np.einsum("abcd,cdab->", Wm, Wm)
    W3 = np.einsum("abcd,cdef,efab->", Wm, Wm, Wm)
    WZZ = np.einsum("abcd,ac,bd->", W, Zu, Zu)
    Z2 = np.trace(Zm @ Zm)
    Z3 = np.trace(Zm @ Zm @ Zm)
    Z4 = np.trace(Zm @ Zm @ Zm @ Zm)
    X = np.einsum("abcd,ac->bd", W, Zu)
    XX = np.einsum("bd,be,df,ef->", X, gi, gi, X)
    return dict(W2=W2, W3=W3, WZZ=WZZ, Z2=Z2, Z3=Z3, Z4=Z4, XX=XX)


def Zn_parts(n, W, Z, R):
    """returns (polynomial part, rational part) of Z_(n), n = 3, 4, 5, arXiv:2509.19016 eqs. eq:z3, eq:z4, eq:z5."""
    I = invariants(W, Z)
    W2, W3, WZZ, Z2, Z3, Z4, XX = (I[k] for k in ("W2", "W3", "WZZ", "Z2", "Z3", "Z4", "XX"))
    D = WZZ * W2 - 2 * W3 * Z2
    if n == 3:
        pol = R ** 3 / 144 + R * W2 / 8 - R * Z2 / 4 + 2.5 * W3 + 3 * WZZ + Z3
        rat = 4.5 * W3 * Z3 * W2 / D
    elif n == 4:
        pol = (R ** 4 / 1728 + R ** 2 * W2 / 48 - R ** 2 * Z2 / 24 + 5 / 6 * R * W3 + R * WZZ + R * Z3 / 3
               - 2.25 * W2 * Z2 + 21 * XX + 0.5 * W2 ** 2 - 3 * Z4 + 1.5 * Z2 ** 2)
        rat = 3 * W3 * Z3 / D * (4 * WZZ + 0.5 * R * W2 + 6 * W3)
    elif n == 5:
        pol = (R ** 5 / 20736 + 5 / 1728 * R ** 3 * W2 - 5 / 864 * R ** 3 * Z2 + 25 / 144 * R ** 2 * W3
               + 5 / 24 * R ** 2 * WZZ + 5 / 72 * R ** 2 * Z3
               + 5 / 24 * R * W2 ** 2 - 1.25 * R * Z4 + 0.625 * R * Z2 ** 2 - 15 / 16 * R * W2 * Z2 + 35 / 4 * R * XX
               + 6.25 * WZZ * W2 + 65 / 12 * Z2 * W3 + 5 / 6 * Z3 * W2 + 11 / 12 * W2 * W3)
        rat = (5 * R * W3 * Z3 / D * (R * W2 / 16 + 1.5 * W3 + WZZ)
               + W3 * Z3 / D * (19 / 6 * Z2 ** 2 + 3.75 * W2 ** 2 - 6 * Z4)
               + W3 / D * (55 / 12 * Z3 * Z2 * W2 - 5 * WZZ * Z2 ** 2)
               + W2 * WZZ / D * (25 / 7 * WZZ * Z2 + Z3 / 6 * (27.5 * W2 + Z2))
               + 5 * W2 ** 2 / D * (0.5 * Z3 ** 2 - 2 / 7 * Z2 * Z4))
    return pol, rat, D, I


def spherical_data(psi, R2d, M):
    """M_{mu nu} = nabla_mu nabla_nu phi / phi (2x2, lower indices, frame gamma = diag(-1,1)).
    Returns W_abcd, Z_ab, R and the 2D scalars eta, tau."""
    gam = np.zeros((4, 4)); gam[0, 0] = 1; gam[1, 1] = 1  # mixed projector gamma_a^c
    sig = np.zeros((4, 4)); sig[2, 2] = 1; sig[3, 3] = 1
    g2i = np.diag([-1.0, 1.0])
    eta_ = np.einsum("ab,ab->", g2i, M)
    tau_ = np.einsum("ab,ac,bd,cd->", M, g2i, g2i, M)
    Om = (2 * psi + R2d + 2 * eta_) / 3
    Th = psi / 2 - R2d / 4

    def asym(P, Q):  # P_[a^c Q_b]^d
        return 0.5 * (np.einsum("ac,bd->abcd", P, Q) - np.einsum("bc,ad->abcd", P, Q))

    mixed = 0.25 * (np.einsum("ac,bd->abcd", gam, sig) - np.einsum("bc,ad->abcd", gam, sig)
                    - np.einsum("ad,bc->abcd", gam, sig) + np.einsum("bd,ac->abcd", gam, sig))
    Wm = Om * (asym(gam, gam) + asym(sig, sig) - mixed)  # W_ab^cd
    W = np.einsum("abef,ec,fd->abcd", Wm, g, g)
    S = (R2d / 4 + eta_ - psi / 2) * np.diag([-1.0, 1.0]) - 2 * M
    Z = np.zeros((4, 4)); Z[:2, :2] = S; Z[2, 2] = Th; Z[3, 3] = Th
    R = R2d - 4 * eta_ + 2 * psi
    return W, Z, R, eta_, tau_


def z2d(n, psi, R2d, eta_, tau_):
    t = (tau_ - eta_ ** 2) / 2
    return ((2 * n - 4) * (2 * n - 3) * psi ** n + 2 * n * (2 * n - 4) * psi ** (n - 1) * eta_
            + n * psi ** (n - 1) * R2d - 4 * n * (n - 1) * psi ** (n - 2) * t)


out = {}

# ---------------- A. validation on random spherical data
val = []
for trial in range(5):
    psi, R2d = rng.normal(size=2)
    M = rng.normal(size=(2, 2)); M = M + M.T
    W, Z, R, eta_, tau_ = spherical_data(psi, R2d, M)
    # algebraic sanity: Weyl traceless, Z traceless
    tr_w = np.abs(np.einsum("ac,abcd->bd", gi, W)).max()
    tr_z = abs(np.einsum("ab,ab->", gi, Z))
    row = {"trace_W": float(tr_w), "trace_Z": float(tr_z)}
    for n in (3, 4, 5):
        pol, rat, D, I = Zn_parts(n, W, Z, R)
        ref = z2d(n, psi, R2d, eta_, tau_)
        row[f"Z{n}_4D"] = float(pol + rat)
        row[f"Z{n}_2D_formula"] = float(ref)
        row[f"relerr{n}"] = float(abs(pol + rat - ref) / abs(ref))
    val.append(row)
out["A_validation_spherical"] = val
out["A_max_relerr"] = {n: max(r[f"relerr{n}"] for r in val) for n in (3, 4, 5)}

# ---------------- B1. Schwarzschild-like point: Zbar = 0, Wbar type D (psi = eta = R2d/2 = q)
q = 0.37
Wb, Zb, Rb, eta_b, tau_b = spherical_data(q, 2 * q, np.diag([-q / 2, q / 2]))  # M^mu_nu = (eta/2) delta
out["B1_background"] = {"max|Zbar|": float(np.abs(Zb).max()), "Rbar": float(Rb),
                        "W2": float(invariants(Wb, Zb)["W2"]), "W3": float(invariants(Wb, Zb)["W3"])}
Za, Zc = traceless_sym(rng), traceless_sym(rng)
W1 = weyl_from_random(rng)


def rat3(W, Z, R=0.0):
    return Zn_parts(3, W, Z, R)[1]


rows = []
for eps in (1e-2, 1e-3, 1e-4, 1e-5):
    ta = rat3(Wb + eps * W1, eps * Za)
    tc = rat3(Wb + eps * W1, eps * Zc)
    tac = rat3(Wb + eps * W1, eps * (Za + Zc))
    rows.append({"eps": eps, "T(Za)/eps": float(ta / eps), "T(Zc)/eps": float(tc / eps),
                 "T(Za+Zc)/eps": float(tac / eps), "additivity_defect/eps": float((tac - ta - tc) / eps)})
out["B1_Schwarzschild_point_rational_term_of_Z3"] = rows
# spherical perturbation directions for comparison (must be additive): perturb the 2D data
dpsi1, dR1, dM1 = 0.3, -0.2, np.array([[0.5, 0.1], [0.1, -0.4]])
dpsi2, dR2, dM2 = -0.1, 0.6, np.array([[-0.2, 0.3], [0.3, 0.1]])


def sph_pert(e1, e2):
    return spherical_data(q + e1 * dpsi1 + e2 * dpsi2, 2 * q + e1 * dR1 + e2 * dR2,
                          np.diag([-q / 2, q / 2]) + e1 * dM1 + e2 * dM2)


rows = []
for eps in (1e-3, 1e-4, 1e-5):
    vals = []
    for (e1, e2) in ((eps, 0), (0, eps), (eps, eps)):
        W, Z, R, _, _ = sph_pert(e1, e2)
        vals.append(rat3(W, Z, R))
    rows.append({"eps": eps, "T1/eps": float(vals[0] / eps), "T2/eps": float(vals[1] / eps),
                 "T12/eps": float(vals[2] / eps), "additivity_defect/eps": float((vals[2] - vals[0] - vals[1]) / eps)})
out["B1_same_point_spherical_directions"] = rows

# ---------------- B2. Hayward-like point: single-function static with Zbar != 0
# f = 1 - 2 M r^2/(r^3 + 2 M l^2), l = 1, M = 5, r = 3
Mh, lh, rh = 5.0, 1.0, 3.0
fH = lambda r: 1 - 2 * Mh * r ** 2 / (r ** 3 + 2 * Mh * lh ** 2)
hstep = 1e-4
f0 = fH(rh)
f1 = (fH(rh + hstep) - fH(rh - hstep)) / (2 * hstep)
f2 = (fH(rh + hstep) - 2 * f0 + fH(rh - hstep)) / hstep ** 2
psiH, etaH, R2H = (1 - f0) / rh ** 2, f1 / rh, -f2
WbH, ZbH, RbH, _, _ = spherical_data(psiH, R2H, np.diag([-etaH / 2, etaH / 2]))
polH, ratH, DH, IH = Zn_parts(3, WbH, ZbH, RbH)
out["B2_background"] = {"psi": psiH, "eta": etaH, "R2d": R2H, "Z3bar": float(IH["Z3"]), "Dbar": float(DH),
                        "Z2bar": float(IH["Z2"]), "W2bar": float(IH["W2"]),
                        "value_from_2D_formula_Z3_2d_minus_polynomial_part":
                            float(z2d(3, psiH, R2H, etaH, etaH ** 2 / 2) - polH)}
dirs = {"nonspherical_1": (weyl_from_random(rng), traceless_sym(rng)),
        "nonspherical_2": (weyl_from_random(rng), traceless_sym(rng)),
        "nonspherical_3_only_Z": (0 * WbH, traceless_sym(rng))}
rows = {}
for name, (dW, dZ) in dirs.items():
    rows[name] = {str(eps): float(rat3(WbH + eps * dW, ZbH + eps * dZ, RbH)) for eps in (1e-3, 1e-4, 1e-5, 1e-6)}
for name, (a1, a2, dM) in {"spherical_1": (0.3, -0.2, np.array([[0.5, 0.1], [0.1, -0.4]])),
                           "spherical_2": (-0.1, 0.6, np.array([[-0.2, 0.3], [0.3, 0.1]]))}.items():
    r_ = {}
    for eps in (1e-3, 1e-4, 1e-5, 1e-6):
        W, Z, R, _, _ = spherical_data(psiH + eps * a1, R2H + eps * a2, np.diag([-etaH / 2, etaH / 2]) + eps * dM)
        r_[str(eps)] = float(rat3(W, Z, R))
    rows[name] = r_
out["B2_Hayward_point_limit_of_rational_term_of_Z3_along_directions"] = rows

# ---------------- B3. FLRW-like point: Wbar = 0, Zbar = z (delta + 4 u u) -> Z^a_b = z diag(-3,1,1,1)
z = 0.8
ZbF = z * (g + 4 * np.outer([1.0, 0, 0, 0], [1.0, 0, 0, 0]))  # Z_ab = z (g_ab + 4 u_a u_b), u_a = (-1,0,0,0) -> u_a u_b e_00
RbF = 1.3
IF = invariants(0 * WbH, ZbF)
out["B3_background"] = {"Z2": float(IF["Z2"]), "Z3": float(IF["Z3"]), "Z4": float(IF["Z4"]),
                        "trace": float(np.einsum("ab,ab->", gi, ZbF))}
Wa, Wc = weyl_from_random(rng), weyl_from_random(rng)
Z1 = traceless_sym(rng)
out["B3_WZbarZbar_for_random_Weyl"] = float(invariants(Wa, ZbF)["WZZ"])
res = {}
for n in (3, 4, 5):
    rows = []
    for eps in (1e-2, 1e-3, 1e-4):
        def T(Wp, Zp=Z1):
            return Zn_parts(n, eps * Wp, ZbF + eps * Zp, RbF)[1]
        t0 = Zn_parts(n, eps * 1e-6 * Wa, ZbF, RbF)[1]  # (almost) background value along Wa
        ta, tc, tac, tam = T(Wa), T(Wc), T(Wa + Wc), T(Wa - Wc)
        rows.append({"eps": eps, "T(Wa)": float(ta), "T(Wc)": float(tc),
                     "T(Wa)/eps": float(ta / eps), "T(Wa)/eps^2": float(ta / eps ** 2),
                     "parallelogram_defect/eps^2": float((tac + tam - 2 * ta - 2 * tc) / eps ** 2),
                     "T(2Wa)-2T(Wa) over eps": float((T(2 * Wa) - 2 * ta) / eps)})
    res[n] = rows
out["B3_FLRW_point_rational_terms"] = res
# first-order (in eps) part of the rational term of Z5 on FLRW: is it linear in the perturbation?
rows = []
for eps in (1e-3, 1e-4, 1e-5):
    def T5(Wp, Zp):
        return Zn_parts(5, eps * Wp, ZbF + eps * Zp, RbF)[1]
    Zc1 = traceless_sym(rng)
    a_, b_, ab_ = T5(Wa, Z1), T5(Wc, Zc1), T5(Wa + Wc, Z1 + Zc1)
    rows.append({"eps": eps, "T5(a)/eps": float(a_ / eps), "T5(b)/eps": float(b_ / eps), "T5(a+b)/eps": float(ab_ / eps),
                 "additivity_defect/eps": float((ab_ - a_ - b_) / eps)})
out["B3_FLRW_point_Z5_first_order_additivity"] = rows
# analytic expectation for n = 3 leading term: -(9/4) (Z3/Z2) W1^2 eps^2
out["B3_expected_n3_coefficient_T/eps^2"] = float(-2.25 * IF["Z3"] / IF["Z2"] * invariants(Wa, ZbF)["W2"])

with open(__file__.replace(".py", ".json"), "w") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps(out, indent=1))
