#!/usr/bin/env python3
"""F6 (part 2): Delta N_eff of gravitons (and of phi quanta) for the variants; the final radiation charge is a^4 rho_r after the decay of chi."""
import math

from common import DNEFF, G_STAR, M_PL_GEV, Q1, build, hbar, save


def main():
    out = []
    cases = [("A", {}), ("A", {"alpha": 1e-3}), ("A", {"alpha": 1e-2}), ("A", {"alpha": 1e-14}), ("A", {"E_b": 5.78e15}), ("A", {"chi0": 1.0}), ("A", {"chi0": 0.1}),
             ("B", {"f": 0.2, "chi0": 0.6}), ("B", {"f": 0.2, "chi0": 0.5}), ("B", {"f": 0.2, "chi0": 0.6, "alpha": 1e-14}),
             ("C", {}), ("C", {"alpha": 1e-5}), ("C", {"m": 1e-14}), ("C", {"m": 1e-16, "alpha": 1e-18}), ("C", {"m": 1e-14, "alpha": 1e-17})]
    for var, kw in cases:
        M, info = build("pd_dovekie_d1", var, **kw)
        c = M.cycle(info["phase"], M.p.chi0, stop_H=info["H0"] if M.p.alpha * M.p.m > 1e-35 else info["H0"])
        q = hbar(M.p.E_b) * Q1
        T = (3 * (M.p.alpha * M.p.m)**2 * 30 / (math.pi**2 * G_STAR))**0.25 * M.p.E_b
        r = {"variant": var, **kw, "m_GeV": M.p.m * M.p.E_b**2 / M_PL_GEV, "T_reh_GeV_from_3Gamma2": T, "radiation_charge": c["R"],
             "delta_N_eff_gravitons": DNEFF * 2 * q / c["R"], "with_phi_quanta": DNEFF * 3 * q / c["R"], "B": M.p.B, "N_today": c["N_stop"],
             "old_radiation_over_final": 4 * q / c["R"]}
        out.append(r)
        print({k: (float(v) if not isinstance(v, str) else v) for k, v in r.items()}, flush=True)
    save("f6b_delta_neff.json", out)


if __name__ == "__main__":
    main()
