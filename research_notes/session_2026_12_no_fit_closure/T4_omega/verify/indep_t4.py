#!/usr/bin/env python3
"""Independent re-derivation of T4 key numbers (verifier). Own Fermi integrals (checked vs quadrature), own TW99,
own R0/R2/R3 field equations, own beta-equilibrium tables. Only the joint-test producer evaluate_table is imported."""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
HBC = 197.3269804
C3 = HBC ** 3
pi2 = math.pi ** 2
W0, LAM = 859.0, 1.05
L4 = LAM * W0 ** 4
ME, MMU = 0.51099895, 105.6583755

# ---- TW99 (Typel-Wolter 1999 published values, typed independently)
TW = dict(M=939.0, ms=550.0, mw=783.0, mr=763.0, gs=10.72854, gw=13.29015, gr=7.32196 / 2,
          s=(1.365469, 0.226061, 0.409704, 0.901995), w=(1.402488, 0.172577, 0.344293, 0.983955), ar=0.515, nref=0.153)


def gTW(which, n):  # n in MeV^3; returns g, dg/dn
    nr = TW["nref"] * C3
    x = n / nr
    if which == "r":
        g = TW["gr"] * math.exp(-TW["ar"] * (x - 1))
        return g, -TW["ar"] * g / nr
    a, b, c, d = TW[which]
    g0 = TW["g" + which]
    f = lambda xx: g0 * a * (1 + b * (xx + d) ** 2) / (1 + c * (xx + d) ** 2)
    h = 1e-6
    return f(x), (f(x + h) - f(x - h)) / (2 * h) / nr


def kF(n):
    return (3 * pi2 * n) ** (1 / 3) if n > 0 else 0.0


def ferm(k, m):
    """eps, P, ns, EF for degeneracy 2."""
    if k <= 0:
        return 0.0, 0.0, 0.0, m
    E = math.hypot(k, m)
    L = math.log((k + E) / m)
    eps = (k * E ** 3 + k ** 3 * E * 0 - 0) if False else None
    eps = (k * E * (k * k + m * m / 2) - m ** 4 * L / 2) / (4 * pi2) * 1.0
    eps = (2 * k * E * (2 * k * k + m * m) - 2 * m ** 4 * L) / (16 * pi2)
    ns = m / pi2 * (k * E - m * m * L) / 2
    P = (k * E * (2 * k * k - 3 * m * m) + 3 * m ** 4 * L) / (24 * pi2)
    return eps, P, ns, E


def ferm_quad(k, m):
    e = quad(lambda p: p * p * math.hypot(p, m), 0, k, epsabs=0, epsrel=1e-13)[0] / pi2
    P = quad(lambda p: p ** 4 / math.hypot(p, m), 0, k, epsabs=0, epsrel=1e-13)[0] / (3 * pi2)
    ns = m * quad(lambda p: p * p / math.hypot(p, m), 0, k, epsabs=0, epsrel=1e-13)[0] / pi2
    return e, P, ns


def lep(mu, m):
    if mu <= m:
        return 0.0, 0.0, 0.0
    k = math.sqrt(mu * mu - m * m)
    e, P, _, _ = ferm(k, m)
    return k ** 3 / (3 * pi2), e, P


class Model:
    """mode: host | R2 | R3 (TW99 host) ; R0 = bare action."""

    def __init__(self, mode):
        self.mode = mode

    def fields(self, npn, nnn):
        n = npn + nnn
        kp, kn = kF(npn), kF(nnn)
        if self.mode == "R0":
            M, g, m = 938.918, 10.12, 782.6
            Cv = g * g / m ** 2
            F = lambda y: M * (ferm(kp, M * y)[2] + ferm(kn, M * y)[2]) + L4 * y * (y * y - 1) - Cv * n * n / y ** 3
            y = brentq(F, 0.5, 1.5, xtol=1e-15, rtol=1e-15) if n > 0 else 1.0
            return 0.0, y
        M = TW["M"]
        gs, _ = gTW("s", n)
        gw, _ = gTW("w", n)
        A = TW["ms"] ** 2 / gs ** 2
        S = gw * gw * n * n / TW["mw"] ** 2

        def phi(y):
            if n <= 0:
                return 0.0
            ym = y if self.mode == "R3" else 1.0
            f = lambda P: A * P - ferm(kp, M * ym - P)[2] - ferm(kn, M * ym - P)[2]
            return brentq(f, 0.0, M * ym * (1 - 1e-12), xtol=1e-12, rtol=1e-15)
        if self.mode == "host" or n <= 0:
            return phi(1.0), 1.0
        if self.mode == "R2":
            s = S / L4
            y = brentq(lambda y: y ** 4 * (y * y - 1) - s, 1.0, 2.0, xtol=1e-16, rtol=1e-15)
            return phi(1.0), y

        def G(y):
            P = phi(y)
            ms_ = M * y - P
            return L4 * y * (y * y - 1) + M * (ferm(kp, ms_)[2] + ferm(kn, ms_)[2]) - S / y ** 3
        y = brentq(G, 0.9, 1.1, xtol=1e-15, rtol=1e-15)
        return phi(y), y

    def eps_fixed(self, npn, nnn, Phi, y):
        """energy density at fixed fields (variational functional)."""
        n = npn + nnn
        kp, kn = kF(npn), kF(nnn)
        if self.mode == "R0":
            M, g, m = 938.918, 10.12, 782.6
            return ferm(kp, M * y)[0] + ferm(kn, M * y)[0] + L4 * (y * y - 1) ** 2 / 4 + g * g * n * n / (2 * m * m * y * y)
        M = TW["M"]
        gs = gTW("s", n)[0]; gw = gTW("w", n)[0]; gr = gTW("r", n)[0]
        ym = y if self.mode == "R3" else 1.0
        e = ferm(kp, M * ym - Phi)[0] + ferm(kn, M * ym - Phi)[0] + TW["ms"] ** 2 * Phi ** 2 / (2 * gs * gs)
        e += gw * gw * n * n / (2 * TW["mw"] ** 2 * y * y) + gr * gr * (npn - nnn) ** 2 / (2 * TW["mr"] ** 2)
        if self.mode in ("R2", "R3"):
            e += L4 * (y * y - 1) ** 2 / 4
        return e

    def thermo(self, npn, nnn):
        """eps, mu_p, mu_n, P via Hellmann-Feynman (partials of the functional at fixed stationary fields, numerical)."""
        Phi, y = self.fields(npn, nnn)
        e = self.eps_fixed(npn, nnn, Phi, y)
        out = []
        for i in (0, 1):
            h = 1e-6 * (npn + nnn)
            a = [npn, nnn]; b = [npn, nnn]
            a[i] += h; b[i] -= h
            # 4-point stencil
            a2 = [npn, nnn]; b2 = [npn, nnn]
            a2[i] += 2 * h; b2[i] -= 2 * h
            d = (-self.eps_fixed(*a2, Phi, y) + 8 * self.eps_fixed(*a, Phi, y) - 8 * self.eps_fixed(*b, Phi, y) + self.eps_fixed(*b2, Phi, y)) / (12 * h)
            out.append(d)
        mup, mun = out
        P = mup * npn + mun * nnn - e
        return e, mup, mun, P, Phi, y


def EA(m, nf, delta=0.0):
    n = nf * C3
    e = m.thermo(0.5 * n * (1 - delta), 0.5 * n * (1 + delta))[0]
    M = 938.918 if m.mode == "R0" else 939.0
    return e / n - M


def esym(m, nf):
    D = lambda h: (EA(m, nf, h) - 2 * EA(m, nf, 0) + EA(m, nf, -h)) / h ** 2
    return 0.5 * (4 * D(0.02) - D(0.04)) / 3


def Psnm(m, nf):
    n = nf * C3
    return m.thermo(0.5 * n, 0.5 * n)[3] / C3


def beta(m, nf):
    n = nf * C3

    def f(yp):
        _, mup, mun, _, _, _ = m.thermo(n * yp, n * (1 - yp))
        mue = mun - mup
        return n * yp - lep(mue, ME)[0] - lep(mue, MMU)[0]
    yp = brentq(f, 1e-9, 0.5, xtol=1e-15, rtol=1e-13)
    e, mup, mun, P, _, _ = m.thermo(n * yp, n * (1 - yp))
    mue = mun - mup
    _, ee, pe = lep(mue, ME)
    _, em, pm = lep(mue, MMU)
    return (e + ee + em) / C3, (P + pe + pm) / C3, yp


def main():
    R = {}
    # Fermi integral check
    R["fermi_check_max_rel"] = max(abs(a - b) / abs(b) for k, mm in ((250.0, 500.0), (400.0, 300.0), (100.0, 939.0))
                                    for a, b in zip(ferm(k, mm)[:3], ferm_quad(k, mm)))
    host = Model("host")
    n0h = brentq(lambda nf: Psnm(host, nf), 0.12, 0.19, xtol=1e-13)
    R["host_n0"] = n0h
    R["host_EA"] = EA(host, n0h)
    dips = {}
    xs = (1.0, 1.5, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0)
    for mode, nref in (("R2", n0h), ("R3", n0h), ("R0", 0.16)):
        m = Model(mode)
        ys = {x: m.fields(0.5 * x * nref * C3, 0.5 * x * nref * C3)[1] for x in xs}
        dips[mode] = {str(x): {"y": ys[x], "D_coupling_pct": 100 * (1 - ys[1.0] / ys[x]), "D_unnormalised_pct": 100 * (1 - 1 / ys[x]),
                               "strength_change_pct": 100 * (1 - (ys[1.0] / ys[x]) ** 2)} for x in xs}
    R["dips"] = dips
    env = {"2.0": (0.378, 1.133), "2.8": (0.581, 1.742), "4.0": (0.364, 1.092)}
    tgt = {str(x): [100 * 0.02 * (x - 1) ** 3 * math.exp(-(x - 1) / 0.6), 100 * 0.06 * (x - 1) ** 3 * math.exp(-(x - 1) / 0.6)] for x in (2.0, 2.8, 4.0)}
    R["target_envelope_recomputed"] = tgt
    R["dip_pass"] = {k: all(env[x][0] <= v[x]["D_coupling_pct"] <= env[x][1] for x in env) and all(v[str(x)]["D_coupling_pct"] > 0 for x in xs if 2 <= x <= 4)
                     for k, v in dips.items()}
    # unnormalised dip also below envelope?
    R["dip_pass_unnormalised"] = {k: all(env[x][0] <= v[x]["D_unnormalised_pct"] <= env[x][1] for x in env) for k, v in dips.items()}
    # R0 nuclear
    r0 = Model("R0")
    R["R0"] = {"EA_0.16": EA(r0, 0.16), "S2_0.10": esym(r0, 0.10), "EPNM_0.10": Model("R0").thermo(0, 0.10 * C3)[0] / (0.10 * C3) - 938.918}
    # zeta_eq
    q = 782.6 / W0
    R["zeta_eq"] = {"g10.12": 6 * q ** 4 / (LAM * 10.12 ** 4), "g13.29": 6 * q ** 4 / (LAM * 13.29015 ** 4)}
    R["kappa_over_L4"] = {"A": 3 * 782.6 ** 4 / (64 * pi2) / L4, "N": -8 * 939 ** 4 / (64 * pi2) / L4}
    # scale C n^2 / L4 at n0
    R["Cn2_over_L4_at_n0"] = gTW("w", n0h * C3)[0] ** 2 * (n0h * C3) ** 2 / TW["mw"] ** 2 / L4
    # beta pressure change vs host
    dP = {}
    for mode in ("R2", "R3"):
        m = Model(mode)
        dP[mode] = {str(x): 100 * (beta(m, x * n0h)[1] / beta(host, x * n0h)[1] - 1) for x in (1.5, 2.0, 3.0, 4.0)}
    R["beta_dP_pct"] = dP
    (HERE / "indep_t4_results.json").write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
