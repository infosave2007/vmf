import json, math, os
import numpy as np
F5 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../H2_one_action_cycle/f5_low_multipoles.json")))["cases"]
OBS = [225.895, 936.92, 692.238, 1501.705, 557.611, 1152.643, 615.846, 697.821, 803.658]
def pen(n, r, fs):
    s = 0.
    for l, o, (a, b, c) in zip(range(2, 11), OBS, F5[n+":P=40.00"]["pieces_aa_ab_bb"]): D = a+2*r*b+r*r*c; s += fs*(2*l+1)*(o/D-o/a+math.log(D/a))
    return s
