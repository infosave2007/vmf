"""Occupation numbers of the main smooth shape: vectorised split-step solver against number() of ../verify_H2_one_action_cycle/v6_quanta.py (DOP853, other variables)."""
from cbg import *
from v6_quanta import number
out = {}
for lab in (MAIN, "edge 2, quintic 2"):
    U, I, o, tr = reference_track(43.6, **SHAPES[lab]); U.C = 249.; U.dl = .0104; ks = [.003, .03, .3, 1., 2.]
    a = numbers(U, tr, ks, [(.0104, 249.)])[0]; b = [float(number(U, o, k, True)) for k in ks]; out[lab] = {"k": ks, "split_step": a.tolist(), "v6_number": b}; print(lab, [f"{x:.5g}/{y:.5g}" for x, y in zip(a, b)], flush=True); json.dump(out, open(HERE/"c13_old_code.json", "w"), indent=1)
