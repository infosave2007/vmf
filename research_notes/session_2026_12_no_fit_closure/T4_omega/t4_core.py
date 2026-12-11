#!/usr/bin/env python3
"""T4 core: NVG-induced density dependence of the effective omega coupling, zero new parameters.

Readings (see declared.json):
  R0  bare bound action (one field: M* = g_s W, m_A = q_phi W, g_omega = 10.12), no host
  R2  TW99 host + W gives only the omega mass (two-condensate)
  R3  TW99 host + full W equation of the bound action (scalar-density source g_s n_s kept; M*_i = M_i y - Phi)
  TGT round-3 target family TW99 x h(x) (hand-inserted; used only as a reference/validation)
The joint test is the repository producer verification/nvg_heldout_joint_likelihood_audit.py (imported, unchanged).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "verification"))
import nvg_heldout_joint_likelihood_audit as JL  # noqa: E402

HBARC, HC3, PI2 = JL.HBARC, JL.HC3, JL.PI2
W0 = 859.0
LAM = 1.05
LAMBDA4 = LAM * W0 ** 4
M_OMEGA_NVG = 782.6
Q_PHI = M_OMEGA_NVG / W0
G_OMEGA_NVG = 10.12
MN_BARE = 938.918
fermi = JL.rmf_fermi
kf = JL.rmf_kf


def U_W(y, L4=LAMBDA4):
    return L4 * (y * y - 1.0) ** 2 / 4.0


def dU_W(y, L4=LAMBDA4):
    return L4 * y * (y * y - 1.0)


# ============================================================================ Chin RHA vacuum loop (sensitivity only, mode R3C)
def chin_V(Ms, M, gamma=4.0):
    Ms = max(Ms, 1e-9)
    d = M - Ms
    return -(gamma / (16 * math.pi ** 2)) * (Ms ** 4 * math.log(Ms / M) + M ** 3 * d - 3.5 * M * M * d * d + 13.0 / 3.0 * M * d ** 3 - 25.0 / 12.0 * d ** 4)


def chin_dV(Ms, M, gamma=4.0):
    Ms = max(Ms, 1e-9)
    d = M - Ms
    return -(gamma / (16 * math.pi ** 2)) * (4 * Ms ** 3 * math.log(Ms / M) + Ms ** 3 - M ** 3 + 7 * M * M * d - 13 * M * d * d + 25.0 / 3.0 * d ** 3)


def chin_V_v(Ms, M, gamma=4.0):
    Ms = np.asarray(Ms, float)
    d = M - Ms
    return -(gamma / (16 * math.pi ** 2)) * (Ms ** 4 * np.log(np.maximum(Ms, 1e-12) / M) + M ** 3 * d - 3.5 * M * M * d * d + 13.0 / 3.0 * M * d ** 3 - 25.0 / 12.0 * d ** 4)


# ============================================================================ R2 / R3 / TGT on the TW99 host
class TW99W(JL.DDModel):
    """TW99 (published, unchanged) + NVG condensate y = W/W0.

    mode 'R2': W gives only the omega mass: vector energy g^2 n^2/(2 m^2 y^2); W eq: L4 y^4 (y^2-1) = (g n/m)^2.
    mode 'R3': in addition M*_i = M_i y - Phi (bound-action Yukawa g_s W with g_s = M/W0 for the vacuum part of the mass);
               W eq: L4 y (y^2-1) + sum_i M_i n_s,i - (g n/m)^2 / y^3 = 0.
    mode 'host': y = 1 (validation).
    mode 'tgt': y = 1, g_omega -> g_omega h(x) (round-3 hand-inserted dip; reference only).
    """

    def __init__(self, mode="R2", L4=LAMBDA4, tgt=(-0.04, 0.6, 0.0)):
        super().__init__("TW99_" + mode, JL.RMF_MODELS["TW99"])
        self.mode, self.L4, self.tgt = mode, float(L4), tgt
        self.n0_host = 0.153  # only for the tgt x-variable: x = n / n_ref of TW99 (round 3 used the host n0 = 0.15301)

    # ---- target family h(x) (only in mode 'tgt')
    def coupling(self, which, nb):
        g, dg = super().coupling(which, nb)
        if self.mode != "tgt" or which != "w":
            return g, dg
        a, b, c = self.tgt
        n0nat = 0.15301 * HC3
        x = nb / n0nat
        u = max(x - 1.0, 0.0)
        h = 1.0 + a * u ** 3 * math.exp(-u / b) + c * u ** 3 / (1.0 + u ** 3)
        dh = (a * (3 * u * u - u ** 3 / b) * math.exp(-u / b) + c * 3 * u * u / (1.0 + u ** 3) ** 2) if u > 0 else 0.0
        return g * h, dg * h + g * dh / n0nat

    # ---- scalar sector with nucleon masses M_i y
    def _phi_root(self, kp, kn, nb, y):
        gs, _ = super().coupling("s", nb)
        A = self.p["m_s"] ** 2 / gs ** 2
        Mp, Mn = self.Mp * y, self.Mn * y
        if self.mode == "R3C":   # Delta E = V(M y - Phi) - V(M - Phi): only the W-dependence of the Dirac sea
            f = lambda Phi: (A * Phi - fermi(kp, Mp - Phi)[2] - fermi(kn, Mn - Phi)[2]
                             - chin_dV(self.Mp * y - Phi, self.Mp) + chin_dV(self.Mp - Phi, self.Mp))
        else:
            f = lambda Phi: A * Phi - fermi(kp, Mp - Phi)[2] - fermi(kn, Mn - Phi)[2]
        hi = min(Mp, Mn) * (1 - 1e-9)
        grid = np.linspace(0.0, hi, 97)
        fv = [f(g) for g in grid]
        for i in range(96):
            if fv[i] < 0 <= fv[i + 1]:
                return brentq(f, grid[i], grid[i + 1], xtol=1e-13, rtol=1e-15, maxiter=200)
        raise RuntimeError("no scalar root")

    def _solve_y(self, kp, kn, nb, gw):
        mw2 = self.p["m_w"] ** 2
        S = gw * gw * nb * nb / mw2          # = C n^2 [MeV^4]
        if self.mode in ("host", "tgt") or nb <= 0:
            return 1.0, self._phi_root(kp, kn, nb, 1.0) if nb > 0 else 0.0
        if self.mode == "R2":
            s = S / self.L4
            y = brentq(lambda y: y ** 4 * (y * y - 1.0) - s, 1.0, 1.0 + s + 1e-15, xtol=1e-16, rtol=1e-15, maxiter=200) if s > 0 else 1.0
            return y, self._phi_root(kp, kn, nb, 1.0)
        # R3: coupled (Phi, y)
        def g(y):
            Phi = self._phi_root(kp, kn, nb, y)
            rs = fermi(kp, self.Mp * y - Phi)[2] * self.Mp + fermi(kn, self.Mn * y - Phi)[2] * self.Mn
            if self.mode == "R3C":
                rs += self.Mp * chin_dV(self.Mp * y - Phi, self.Mp)
            return dU_W(y, self.L4) + rs - S / y ** 3
        y = brentq(g, 0.95, 1.05, xtol=1e-15, rtol=1e-15, maxiter=200)
        return y, self._phi_root(kp, kn, nb, y)

    def state(self, n_p, n_n):
        p = self.p
        nb = n_p + n_n
        n3 = n_p - n_n
        gs, dgs = self.coupling("s", nb)
        gw, dgw = self.coupling("w", nb)
        gr, dgr = self.coupling("r", nb)
        kp, kn = kf(n_p), kf(n_n)
        y, Phi = self._solve_y(kp, kn, nb, gw)
        ym = y if self.mode in ("R3", "R3C") else 1.0
        ep, pp, rsp, Ep = fermi(kp, self.Mp * ym - Phi)
        en, pn, rsn, En = fermi(kn, self.Mn * ym - Phi)
        ms2, mw2, mr2 = p["m_s"] ** 2, p["m_w"] ** 2, p["m_r"] ** 2
        sigma = Phi / gs
        omega = gw * nb / (mw2 * y * y)
        rho = gr * n3 / mr2
        SigmaR = dgw * omega * nb + dgr * rho * n3 - dgs * sigma * (rsp + rsn)
        if self.mode == "R3C" and nb > 0:   # rearrangement of Delta E through Phi = g_s(n) sigma
            SigmaR += dgs * sigma * (-chin_dV(self.Mp * y - Phi, self.Mp) + chin_dV(self.Mp - Phi, self.Mp))
        Vw, Vr = gw * omega, gr * rho
        Uw = U_W(y, self.L4) if self.mode in ("R2", "R3", "R3C") else 0.0
        if self.mode == "R3C" and nb > 0:
            Uw += chin_V(self.Mp * y - Phi, self.Mp) - chin_V(self.Mp - Phi, self.Mp)
        eps = ep + en + 0.5 * ms2 * sigma ** 2 + 0.5 * mw2 * y * y * omega ** 2 + 0.5 * mr2 * rho ** 2 + Uw
        P = pp + pn - 0.5 * ms2 * sigma ** 2 + 0.5 * mw2 * y * y * omega ** 2 + 0.5 * mr2 * rho ** 2 + nb * SigmaR - Uw
        Phi_eff = Phi + self.Mp * (1.0 - ym)        # M - M*  (for S = -Phi_eff and m*/M)
        return {"eps": eps, "P": P, "mu_p": Ep + Vw + Vr + SigmaR, "mu_n": En + Vw - Vr + SigmaR, "Phi": Phi_eff, "Phi_sigma": Phi,
                "VLDA": Vw + SigmaR, "SigmaR": SigmaR, "y": y, "omega": omega, "gw": gw}

    # ground state: global minimum over (Phi, y) at fixed densities
    def energy_Phi_y(self, Phi, y, n_p, n_n):
        nb = n_p + n_n
        gs, _ = self.coupling("s", nb)
        gw, _ = self.coupling("w", nb)
        kp, kn = kf(n_p), kf(n_n)
        ym = y if self.mode in ("R3", "R3C") else 1.0
        e = (JL.rmf_fermi_v(kp, self.Mp * ym - Phi)[0] + JL.rmf_fermi_v(kn, self.Mn * ym - Phi)[0]
             + 0.5 * self.p["m_s"] ** 2 / gs ** 2 * Phi ** 2)
        if self.mode == "R3C":
            e = e + chin_V_v(self.Mp * ym - Phi, self.Mp) - chin_V_v(self.Mp - Phi, self.Mp)
        if self.mode in ("R2", "R3", "R3C"):
            e = e + U_W(y, self.L4) + gw * gw * nb * nb / (2 * self.p["m_w"] ** 2 * y * y)
        return e

    def ground_state_2d(self, dens_yp, n_phi=801, ys=None):
        if ys is None:
            ys = np.concatenate([np.linspace(0.30, 0.99, 70), np.linspace(0.99, 1.01, 81), np.linspace(1.01, 1.6, 60)])
        ok, worst = True, -math.inf
        for (n_fm3, yp, lab) in dens_yp:
            n = n_fm3 * HC3
            n_p, n_n = n * yp, n * (1 - yp)
            s = self.state(n_p, n_n)
            e_d = float(self.energy_Phi_y(np.array([s["Phi_sigma"]]), s["y"], n_p, n_n)[0])
            emin = math.inf
            for y in ys:
                ym = y if self.mode in ("R3", "R3C") else 1.0
                grid = np.linspace(0.0, min(self.Mp, self.Mn) * ym * (1 - 1e-9), n_phi)
                emin = min(emin, float(np.min(self.energy_Phi_y(grid, y, n_p, n_n))))
            gap = (e_d - emin) / n   # > 0 would mean a lower state exists (beyond grid resolution)
            worst = max(worst, gap)
            if gap > 1e-6:
                ok = False
        return {"valid": ok, "max_design_minus_gridmin_per_baryon_MeV": worst, "n_points": len(dens_yp)}

    def saturation(self):
        out = super().saturation()
        s0 = self.snm(out["n0"])
        out["mstar"] = (self.Mp - s0["Phi"]) / self.Mp
        out["y_n0"] = s0["y"]
        return out


# ============================================================================ R0 bare bound action
class BareNVG(JL.RMFBase):
    """Bound action alone: eps = sum_i eps_kin(k_i, M y) + L4 (y^2-1)^2/4 + Cv n^2/(2 y^2), W eq solved exactly."""
    name = "R0_bare_action"

    def __init__(self, M=MN_BARE, g=G_OMEGA_NVG, m_om=M_OMEGA_NVG, L4=LAMBDA4):
        self.Mn = self.Mp = float(M)
        self.Cv = g * g / m_om ** 2
        self.L4 = float(L4)

    def _F(self, y, kp, kn, n):
        return (fermi(kp, self.Mp * y)[2] * self.Mp + fermi(kn, self.Mn * y)[2] * self.Mn + dU_W(y, self.L4)
                - self.Cv * n * n / y ** 3)

    def solve_y(self, kp, kn, n):
        if n <= 0:
            return 1.0
        return brentq(lambda y: self._F(y, kp, kn, n), 0.5, 1.5, xtol=1e-15, rtol=1e-15, maxiter=200)

    def energy_y(self, y, n_p, n_n):
        kp, kn = kf(n_p), kf(n_n)
        n = n_p + n_n
        y = np.asarray(y, float)
        return (JL.rmf_fermi_v(kp, self.Mp * y)[0] + JL.rmf_fermi_v(kn, self.Mn * y)[0] + U_W(y, self.L4)
                + self.Cv * n * n / (2 * y * y))

    def state(self, n_p, n_n):
        n = n_p + n_n
        kp, kn = kf(n_p), kf(n_n)
        y = self.solve_y(kp, kn, n)
        ep, pp, rsp, Ep = fermi(kp, self.Mp * y)
        en, pn, rsn, En = fermi(kn, self.Mn * y)
        V = self.Cv * n / y ** 2
        Uw = U_W(y, self.L4)
        eps = ep + en + Uw + 0.5 * V * n
        P = pp + pn - Uw + 0.5 * V * n
        return {"eps": eps, "P": P, "mu_p": Ep + V, "mu_n": En + V, "Phi": self.Mp * (1 - y), "VLDA": V, "SigmaR": 0.0, "y": y}

    def ground_state_1d(self, dens_yp):
        ys = np.linspace(0.02, 2.0, 40001)
        ok, worst = True, -math.inf
        for (n_fm3, yp, lab) in dens_yp:
            n = n_fm3 * HC3
            s = self.state(n * yp, n * (1 - yp))
            e = self.energy_y(ys, n * yp, n * (1 - yp))
            ed = float(self.energy_y(np.array([s["y"]]), n * yp, n * (1 - yp))[0])
            gap = (ed - float(e.min())) / n
            worst = max(worst, gap)
            if gap > 1e-6:
                ok = False
        return {"valid": ok, "max_design_minus_gridmin_per_baryon_MeV": worst, "n_points": len(dens_yp)}


# ============================================================================ helpers
def thermo_check(model, xs=(0.5, 1.0, 2.0, 3.0, 4.0), n0=0.16, delta=0.0):
    """max |P - n^2 d(eps/n)/dn| / |P| at fixed proton fraction."""
    worst = 0.0
    for x in xs:
        n = x * n0 * HC3
        h = 1e-4 * n

        def e_over_n(nn):
            s = model.state(0.5 * nn * (1 - delta), 0.5 * nn * (1 + delta))
            return s["eps"] / nn
        d = (e_over_n(n + h) - e_over_n(n - h)) / (2 * h)
        P = model.state(0.5 * n * (1 - delta), 0.5 * n * (1 + delta))["P"]
        worst = max(worst, abs(P - n * n * d) / max(abs(P), 1e-9 * n * 939))
    return worst


def dip_curve(model, xs, n0_fm3):
    ys = {x: model.snm(x * n0_fm3)["y"] for x in xs}
    y1 = model.snm(n0_fm3)["y"]
    return {str(x): {"y": ys[x], "D_percent": 100.0 * (1.0 - y1 / ys[x])} for x in xs}
