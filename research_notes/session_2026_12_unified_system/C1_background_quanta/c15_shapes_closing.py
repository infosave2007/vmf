"""Closing for every shape and all ten fits at light chi (m=1e-15), with q(C=190) of the shape plus gravitons, and with the chi quanta alone; penalty of each shape at m=1e-13 from c8."""
from cfit import *
from c5_threshold import RG, PP
from c11_penalty import pen, K
T = json.load(open(HERE/"c5_threshold.json"))["fits"]; c8 = json.load(open(HERE/"c8_shapes_chi0.json")); out = {}
for lab in SHAPES:
    q = q_of_C(lab)(190.); row = {"q_chi": q}
    for nm, x in (("with_gravitons", q+2*Q1T), ("chi_alone", q)):
        P = float(np.interp(math.log(x), np.log(RG), PP)); row[nm] = {"total": x, "P": P, "trapped_fits": [n for n, r in T.items() if P > r["P_max"]]}
    r = c8["shape|1e-13|1e-20|%s|pd_dovekie_d1|0.5" % lab]; row["m1e-13"] = {k: r[k] for k in ("P", "C", "r_shift", "R_today", "cycles")}|{"worst_penalty": max(max(pen(n, r["r_shift"])) for n in K)}
    out[lab] = row; print("%-48s q %.4g P %.2f trapped %s | alone %d of 10 trapped | pen %.2f r %.3f" % (lab, q, row["with_gravitons"]["P"], row["with_gravitons"]["trapped_fits"], len(row["chi_alone"]["trapped_fits"]), row["m1e-13"]["worst_penalty"], r["r_shift"]))
json.dump(out, open(HERE/"c15_shapes_closing.json", "w"), indent=1)
