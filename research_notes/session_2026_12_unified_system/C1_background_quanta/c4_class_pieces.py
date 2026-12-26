"""C_l(r)=aa+2 r ab+r^2 bb at l=2..40 from CLASS for the ten fits (functions of ../verify_H2_one_action_cycle/v5_class.py, own scratch)."""
import json, os, sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent/"verify_H2_one_action_cycle"))
import v5_class as v
v.K = os.environ["UNI_SCRATCH"]+"/work_c_background/"
out = {}
for n, r in v.fit.items():
    z, p, q = v.cl(r, 0.), v.cl(r, v.U), v.cl(r, -v.U); ab, bb = (p-q)/4, (p+q)/2-z
    out[n] = {"aa": z[:31].tolist(), "ab": ab[:31].tolist(), "bb": bb[:31].tolist(), "check_A_shift": v.costs(z+2*.4915*ab+.4915**2*bb, z)}; print(n, out[n]["check_A_shift"], flush=True)
    json.dump(out, open(H/"c4_class_pieces.json", "w"))
