#!/usr/bin/env python3
"""K step 4: analytic linear theory of the closed GH bounce (spherical 2D theory) against the numerical evolution.

(a) Local law (derived in k1_derive.py): for q = u/x (Misner-Sharp mean density over local density),
        d ln|q-1| / d ln a = lambda(x) = (x-1)/(x+1)      (radiation; a = areal scale factor of the fluid element),
    valid where the mode is longer than the curvature radius ell (a >> n).  lambda -> +1 in the quasi-de Sitter phase:
    decay during contraction, growth during expansion.  GR limit (x -> 0): lambda = -1.
(b) Rigid quasi-de Sitter limit (x >> 1): the comoving density contrast D_n of the S^3 harmonic n obeys
        D'' = (2 a^2 - omega^2) D,  a = 1/cos(eta),  omega^2 = (n^2-1)/3,  eta = conformal time from the bounce,
    general solution D = alpha [cos(w eta) + tan(eta) sin(w eta)/w] + beta [sin(w eta) - tan(eta) cos(w eta)/w],
    i.e. D = delta~ - 4 (a'/a) theta with a conformal acoustic oscillator (delta~, theta) of constant amplitude.
    Super-curvature behaviour: D ~ a (tilt mode) and D ~ a^-2 (curvature mode).
    alpha, beta are fixed by D and D' at the bounce (no fit); then the whole history is compared.
(c) Scaling with x_b of the growth between the bounce and x = 1 (expanding side) and of the curvature mode.
"""
import json
from pathlib import Path

import numpy as np

import k_lib as kl

OUT = Path(__file__).with_suffix(".json")
res = {}

# ---------------------------------------------------------------- (a) local rate of q - 1
rows = []
for xb, A, Nc in ((1e8, 1e-5, 128), (1e12, 1e-5, 128), (1e12, 1e-5, 256)):
    G = kl.Grid(Nc)
    pidx = [Nc // 2, Nc // 4, (3 * Nc) // 4]            # equator, chi = pi/4, 3 pi/4
    r = kl.evolve(xb, "P1", A, Nc=Nc, rtol=1e-12, probes=pidx, max_step=0.002)
    S = r["series"]
    t = S["t"]; pr = np.array(S["probe"]); npb = len(pidx)
    lnq, lnx, b = pr[:, :npb], pr[:, npb:2 * npb], pr[:, 2 * npb:]
    tb = r["t_bounce"]
    for side, mask in (("contracting", t < tb), ("expanding", t > tb)):
        for ip, lab in enumerate(("equator", "pi/4", "3pi/4")):
            qm1 = np.expm1(lnq[mask, ip]); xx = np.exp(lnx[mask, ip]); bb = b[mask, ip]
            for xt in (3.0, 10.0, 1e2, 1e3, 1e4, 1e5, 1e6):
                if xt > 0.03 * xb:
                    continue
                j = int(np.argmin(np.abs(np.log(xx) - np.log(xt))))
                if j < 3 or j > len(xx) - 4:
                    continue
                sl = slice(j - 3, j + 4)
                if np.any(qm1[sl] * qm1[j] <= 0):
                    continue
                rate = np.polyfit(bb[sl], np.log(np.abs(qm1[sl])), 1)[0]       # local finite-difference slope, 7 points
                a_here = float(np.exp(bb[j]))
                rows.append({"x_b": xb, "Nc": Nc, "side": side, "point": lab, "x": float(xx[j]), "a_over_ell": a_here,
                             "rate_numerical": float(rate), "rate_analytic": float((xx[j] - 1) / (xx[j] + 1)),
                             "diff": float(rate - (xx[j] - 1) / (xx[j] + 1)), "q_minus_1": float(qm1[j])})
res["a_local_rate_of_q_minus_1"] = rows
sel = [r_ for r_ in rows if r_["a_over_ell"] > 10 and r_["x"] >= 3]
res["a_max_abs_diff_for_a_over_ell_gt_10"] = float(max(abs(r_["diff"]) for r_ in sel))
res["a_max_rel_diff_for_a_over_ell_gt_10"] = float(max(abs(r_["diff"] / r_["rate_analytic"]) for r_ in sel))
print("(a) local rate: n =", len(sel), " max |num - analytic| for a > 10 ell:", res["a_max_abs_diff_for_a_over_ell_gt_10"],
      " max relative:", res["a_max_rel_diff_for_a_over_ell_gt_10"])
for r_ in rows:
    if r_["Nc"] == 128 and r_["point"] == "equator":
        print("   x_b=%g %-11s x=%-9.3g a=%-8.3g rate num %.4f analytic %.4f" % (r_["x_b"], r_["side"], r_["x"], r_["a_over_ell"], r_["rate_numerical"], r_["rate_analytic"]))

# ---------------------------------------------------------------- (b) conformal oscillator, comoving contrast D_n
osc = []
for xb, prof, A, Nc in ((1e8, "P3", 1e-5, 128), (1e8, "P3", 1e-5, 256), (1e12, "P3", 1e-5, 128), (1e8, "P1", 1e-5, 128), (1e8, "V1", 1e-8, 128)):
    r = kl.evolve(xb, prof, A, Nc=Nc, rtol=1e-12, max_step=0.002)
    S = r["series"]; t = np.array(S["t"]); Dn = np.array(S["Dn"]); tb = r["t_bounce"]
    eta = t - tb
    xc = np.array(S["xc"])
    mask = (xc > 1e3) & (np.abs(eta) < np.pi / 2 - 1e-6)
    for n in (2, 3, 4, 5, 6):
        D = Dn[:, n - 1]
        w = np.sqrt((n * n - 1) / 3.0)
        j0 = int(np.argmin(np.abs(eta)))
        sl = slice(j0 - 4, j0 + 5)
        c = np.polyfit(eta[sl], D[sl], 4)                # local quartic interpolation at the bounce (not a fit of the model)
        alpha, D1 = float(np.polyval(c, 0.0)), float(np.polyval(np.polyder(c), 0.0))
        scale = float(np.max(np.abs(D[mask])))
        if scale < 1e-13:
            continue
        if n == 2:
            model = alpha / np.cos(eta)                  # omega = 1: only the tilt solution exists, D = alpha a
            beta = 0.0
        else:
            beta = D1 * w / (w * w - 1)
            model = alpha * (np.cos(w * eta) + np.tan(eta) * np.sin(w * eta) / w) + beta * (np.sin(w * eta) - np.tan(eta) * np.cos(w * eta) / w)
        err = float(np.max(np.abs(D[mask] - model[mask])) / scale)
        osc.append({"x_b": xb, "prof": prof, "A": A, "Nc": Nc, "n": n, "omega": float(w), "alpha": alpha, "beta": beta,
                    "max|D| in range": scale, "D_at_start_of_range": float(D[mask][0]), "D_at_end_of_range": float(D[mask][-1]),
                    "max_abs_dev_over_max|D| (range x_c > 1e3)": err, "points": int(np.sum(mask)),
                    "a_max_in_range": float(1 / np.cos(np.max(np.abs(eta[mask]))))})
        print("(b) x_b=%g %s Nc=%d n=%d  alpha %.4e beta %.4e  max|D| %.3e  max dev/max|D| %.2e  (a up to %.1f)" % (xb, prof, Nc, n, alpha, beta, scale, err, osc[-1]["a_max_in_range"]))
# a harmonic counts as excited if its amplitude is above 1e-2 of the leading harmonic of the same run;
# n = 2 is never excited (it is removed by the integral constraint of the closed universe), the rest is round-off
for o in osc:
    lead = max(o2["max|D| in range"] for o2 in osc if (o2["x_b"], o2["prof"], o2["Nc"]) == (o["x_b"], o["prof"], o["Nc"]))
    o["excited"] = bool(o["max|D| in range"] > 1e-2 * lead)
res["b_conformal_oscillator"] = osc
res["b_max_relative_deviation_excited_modes"] = float(max(o["max_abs_dev_over_max|D| (range x_c > 1e3)"] for o in osc if o["excited"]))
res["b_number_of_excited_modes_compared"] = int(sum(o["excited"] for o in osc))
print("(b) excited modes compared:", res["b_number_of_excited_modes_compared"], " max deviation / max|D|:", res["b_max_relative_deviation_excited_modes"])

# ---------------------------------------------------------------- (c) scaling with x_b from the scan file
scan = json.loads(Path("k3_scan.json").read_text())
sc = []
for prof in ("P1", "P2", "P3", "V1"):
    for xb in (10.0, 1e2, 1e3, 1e4, 1e6, 1e8, 1e10, 1e12):
        A = 1e-5 if not (prof == "V1" and xb >= 1e8) else 1e-8
        key = f"xb={xb:g}|{prof}|A={A:g}"
        d = scan["runs"].get(key, {})
        s = d.get("Nc=128,rtol=1e-11")
        if not s or s["status"] != "done":
            continue
        bg = kl.background(xb)
        amp = A if prof != "V1" else s["beta"]
        pred = ((xb + 1) ** 2 / (4 * xb)) ** 0.25
        sc.append({"prof": prof, "x_b": xb, "A": A, "amplitude_used (A or beta)": amp, "efolds": 0.25 * np.log(xb),
                   "contrast_bounce/amp": s["contrast_at_bounce"] / amp, "qdev_bounce/amp": s["qdev_at_bounce"] / amp,
                   "contrast_end/amp": s["contrast_end"] / amp, "qdev_end/amp": s["qdev_end"] / amp,
                   "G = qdev_end/qdev_bounce": s["qdev_end"] / s["qdev_at_bounce"], "G_local_law ((x_b+1)^2/4x_b)^(1/4)": pred,
                   "G/G_local_law": s["qdev_end"] / s["qdev_at_bounce"] / pred,
                   "qdev_end/(amp x_b^(1/4))": s["qdev_end"] / amp / xb ** 0.25,
                   "contrast_end/(amp x_b^(1/4))": s["contrast_end"] / amp / xb ** 0.25})
for i in range(len(sc)):
    if i > 0 and sc[i]["prof"] == sc[i - 1]["prof"]:
        sc[i]["exponent dlnG/dln x_b vs previous x_b"] = float(np.log(sc[i]["G = qdev_end/qdev_bounce"] / sc[i - 1]["G = qdev_end/qdev_bounce"]) / np.log(sc[i]["x_b"] / sc[i - 1]["x_b"]))
res["c_scaling_with_x_b"] = sc
for s_ in sc:
    print("(c) %s x_b=%-6g bounce: contrast/amp %.4f qdev/amp %.4f | end: qdev/amp %.4g  G %.4g  G/local-law %.3f  exponent %s  qdev_end/(amp x_b^1/4) %.4f"
          % (s_["prof"], s_["x_b"], s_["contrast_bounce/amp"], s_["qdev_bounce/amp"], s_["qdev_end/amp"], s_["G = qdev_end/qdev_bounce"], s_["G/G_local_law"],
             ("%.4f" % s_["exponent dlnG/dln x_b vs previous x_b"]) if "exponent dlnG/dln x_b vs previous x_b" in s_ else "-", s_["qdev_end/(amp x_b^(1/4))"]))
# curvature mode: V1 has beta = 2 A a0^2 H0^2 ~ A x_b^(1/2): contrast at the bounce per unit A
cm = []
for xb in (10.0, 1e2, 1e3, 1e4, 1e6, 1e8, 1e10, 1e12):
    for A in (1e-8, 1e-5):
        s = scan["runs"].get(f"xb={xb:g}|V1|A={A:g}", {}).get("Nc=128,rtol=1e-11")
        if s and s["status"] == "done" and s["beta"] < 0.2:
            cm.append({"x_b": xb, "A": A, "beta": s["beta"], "contrast_bounce/A": s["contrast_at_bounce"] / A,
                       "contrast_bounce/(A x_b^(1/2))": s["contrast_at_bounce"] / A / xb ** 0.5,
                       "contrast_end/(A x_b^(3/4))": s["contrast_end"] / A / xb ** 0.75})
            break
res["c_curvature_mode_V1"] = cm
for c_ in cm:
    print("(c) V1 x_b=%-6g contrast_bounce/A %.4g  /(A x_b^1/2) %.4f   contrast_end/(A x_b^3/4) %.4f" % (c_["x_b"], c_["contrast_bounce/A"], c_["contrast_bounce/(A x_b^(1/2))"], c_["contrast_end/(A x_b^(3/4))"]))
OUT.write_text(json.dumps(res, indent=1, default=float))
