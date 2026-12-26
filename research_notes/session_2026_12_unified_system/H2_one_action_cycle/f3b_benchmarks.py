#!/usr/bin/env python3
"""F3b: amplitude closed at chi_0<=1 for the two benchmarks, with one number (E_b at C=1, or C at E_b=2.2e16) fitted to A_s."""
import math

from common import A_S, build, deltaN, save
from f3_spectrum import spectrum


def main():
    out = {}
    for lab, var, kw, E0 in (("A chi0=0.5", "A", {}, 5.78e15), ("A chi0=1.0", "A", {"chi0": 1.0}, 7.35e15), ("B f=0.2 theta0=3.0", "B", {"f": 0.2, "chi0": 0.6}, 2.45e15),
                             ("B f=0.2 theta0=2.5", "B", {"f": 0.2, "chi0": 0.5}, 4.3e15)):
        M, info = build("pd_d1", var, **kw)
        h = 0.1 * (math.pi - M.p.chi0 / M.p.f) / (M.p.chi0 / M.p.f) if M.p.f else 0.04
        N1 = deltaN(M, info, ("radiation",), h)["radiation"]["N1"]
        s = spectrum(M, info)
        r = {"N1": N1, "C_at_2.2e16_for_ns_0.965": N1**2 * s["P_chi_fitted"] / A_S, "C_at_2.2e16_for_delta0": N1**2 * s["P_chi_delta0"] / A_S,
             "n_s_delta0": s["n_s_delta0"], "delta": s["delta_for_ns"]}
        E = E0
        for _ in range(3):
            M, info = build("pd_d1", var, E_b=E, **kw)
            s = spectrum(M, info)
            As = N1**2 * s["P_chi_fitted"]
            E *= (A_S / As)**0.25
        end = M.cycle(info["phase"], M.p.chi0)
        r.update(E_b_GeV_at_C1=E, A_s=As, delta_at_that_E_b=s["delta_for_ns"], m_GeV=M.p.m * E**2 / 2.435e18, phase_error=end["phase_end"] - info["phase"],
                 ns_window_1sigma_0p0042_in_delta=0.0042 / abs(s["dns_ddelta"]), E_b_window_for_As_1p5percent=E * 0.015 / 4)
        out[lab] = r
        print(lab, {k: float(v) for k, v in r.items()}, flush=True)
    save("f3b_benchmarks.json", out)


if __name__ == "__main__":
    main()
