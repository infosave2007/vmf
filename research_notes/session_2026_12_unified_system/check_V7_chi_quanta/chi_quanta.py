"""Third check of the V7 light-field quanta: the V8 tensor routine of cuscuton-cycles with exp(2b(phi)) of V7 inserted.

Usage: python3 chi_quanta.py /path/to/cuscuton-cycles/verification
Direct variables: chi and p = a^3 F chidot, F = exp(2b); F = 1 after the bounce, so the final number is that of a
free massless scalar. One polarization of the graviton is the case F = 1 (control: V8 gives Delta N_eff = 0.0077).
"""
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402
import research_lqc_cuscuton_v7_origin_structure as v7  # noqa: E402
import research_lqc_cuscuton_v8_data_comparison as v8  # noqa: E402
from research_lqc_cuscuton_v8_data_comparison import v6  # noqa: E402

DELTA = json.load(open(Path(sys.argv[1]) / "research_lqc_cuscuton_v7_origin_structure.json"))
DELTA = next(s for k, s in DELTA.items() if k.startswith("section2"))["kinetic_exponent_shift_delta"]
REF = v6.reference_cycle()
MODEL = v7.Background(REF)
TRACE, END = MODEL.full()


def smooth_factor(phi, width):
    """V7 b(phi) with the jump of b'' at phi=40 removed.
    width>0: the quadratic well edge is continued past 40 and switched off over width.
    width<0: b is brought to zero with zero b'' over |width| before 40."""
    f = phi % v7.PERIOD
    if width < 0 and f > v7.PERIOD + width:
        b, bp, _ = v7.kinetic_factor(phi, DELTA)
        x = (v7.PERIOD - f) / -width
        s, sp = x**3 * (10 - 15 * x + 6 * x * x), 30 * x**2 * (1 - x)**2 / width
        return b * s, bp * s + b * sp
    if width <= 0 or f >= width:
        return v7.kinetic_factor(phi, DELTA)[:2]
    w = math.pi / v7.PERIOD
    q = (1 + DELTA) * v7.WELL
    x = 1 - f / width
    s, sp = x**3 * (10 - 15 * x + 6 * x * x), -30 * x**2 * (1 - x)**2 / width
    return -q * math.sin(w * f)**2 * s, -q * w * math.sin(2 * w * f) * s - q * math.sin(w * f)**2 * sp


def number(job):
    e, use_f, depth, *width = job
    width = width[0] if width else 0.0
    k = 10.0**e * math.exp(END[5])
    fac = lambda phi: smooth_factor(phi, width) if use_f else (0.0, 0.0)  # noqa: E731
    for br, sg, y in TRACE:
        if sg < 0:
            b = MODEL.background(y, br, sg)
            beta, bp = fac(y[0])
            if br == "bounce" or k * math.exp(-y[5]) < depth * max(abs(b["H"]), abs(b["H"] + bp * b["v"])):
                break
    a, H = math.exp(y[5]), b["H"] + bp * b["v"]
    # Rescale chi by exp(beta0): the scale of F at the start drops out of the equations.
    h = 1 / (a * math.sqrt(2 * k))
    mom = k * a * a * h

    def extra(s, _b, _W, _wd):
        a3f = math.exp(3 * s[5] + 2 * (fac(s[0])[0] - beta))
        g = k * k * math.exp(s[5] + 2 * (fac(s[0])[0] - beta))
        return [s[8] / a3f, s[9] / a3f, -g * s[6], -g * s[7]]

    y = v8.through_bounce(MODEL, np.array([*y, h, 0.0, -H * h * a**3, -mom]), br, extra,
                          (1e-11 * h,) * 2 + (1e-11 * mom,) * 2,
                          lambda s, b: k * math.exp(-s[5]) / b["H"] / depth - 1, 0.02)
    a, H = math.exp(y[5]), MODEL.background(y, "density")["H"]
    z = math.exp(fac(y[0])[0] - beta)   # sqrt(F/F0) after the bounce
    mode = a * z * complex(y[6], y[7])
    rate = a * H * mode + complex(y[8], y[9]) / (a * z)
    wronskian = 2 * (mode * rate.conjugate()).imag
    return float(abs(rate)**2 / (2 * k) + k * abs(mode)**2 / 2 - 0.5), wronskian


if __name__ == "__main__":
    ex = np.arange(-16, 25) / 16
    with Pool(4) as pool:
        # Depth grows with k: the zeroth-order vacuum leaves an error of about depth^-2 in the number, times k^4 in energy.
        n_f = pool.map(number, [(e, True, 300.0 if e < 0 else 3000.0) for e in ex], 1)
        n_1 = pool.map(number, [(e, False, 300.0 if e < 0 else 3000.0) for e in ex], 1)
        deep = pool.map(number, [(e, True, 10000.0) for e in (-0.5, 0.0, 0.5, 0.875)], 1)
        smooth = {w: pool.map(number, [(e, True, 300.0 if e < 0 else 3000.0, w) for e in ex], 1) for w in (-2.0, -1.0, -0.25, 0.25, 1.0)}
    charge = v8.radiation_charge(REF, 0.0)

    def total(ns, pol):
        s = [pol * v7.HBAR * 10**(4 * e) * n[0] / (2 * math.pi**2) / charge for e, n in zip(ex, ns)]
        return float(np.trapezoid(s, ex * math.log(10))), s

    r_f, s_f = total(n_f, 1)
    r_1, s_1 = total(n_1, 2)
    out = {"delta": DELTA, "log10_k_over_a": ex.tolist(), "chi_number": [n[0] for n in n_f], "tensor_number": [n[0] for n in n_1],
           "wronskian_error": max(abs(n[1] / n_f[0][1] - 1) for n in n_f + n_1),
           "chi_number_deep_start": {str(e): n[0] for e, n in zip((-0.5, 0.0, 0.5, 0.875), deep)},
           "rho_chi_over_rho_r": r_f, "delta_N_eff_chi_if_free": r_f * v8.DNEFF_PER_RATIO,
           "delta_N_eff_gravitons": r_1 * v8.DNEFF_PER_RATIO,
           "peak_k_over_a": 10**float(ex[int(np.argmax(s_f))]), "spectrum_edge_over_peak": [s_f[0] / max(s_f), s_f[-1] / max(s_f)]}
    out["smoothed_F"] = {str(w): {"delta_N_eff": total(n, 1)[0] * v8.DNEFF_PER_RATIO, "chi_number": [m[0] for m in n],
                                  "edge_over_peak": total(n, 1)[1][-1] / max(total(n, 1)[1])} for w, n in smooth.items()}
    Path(__file__).with_name("chi_quanta.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if "number" not in k or "deep" in k}, indent=1))
    print({w: (r["delta_N_eff"], r["edge_over_peak"]) for w, r in out["smoothed_F"].items()})
    print([(round(float(e), 3), round(n[0], 4)) for e, n in zip(ex, n_f)][::3])
