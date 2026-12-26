"""Shift at which the penalty of pd_d1 reaches 2, sky fraction 0.86 and 1, by direct CLASS runs; the same for the main fit."""
from pts import *
if __name__ == "__main__":
    out = {}
    for f in ("pd_d1", "pd_union3_d1", "pd_dovekie_d1"):
        d0 = spectrum(f, 0.); t = [(r, cost(spectrum(f, r), d0)) for r in (.2, .27, .33, .36, .39, .41, .43, .46, .4912)]; x, y = map(np.array, zip(*t)); out[f] = dict(table=[(a, .86*b, b) for a, b in t], r_at_2=float(np.interp(2/.86, y, x)) if y[-1]*.86 > 2 else None, r_at_2_fsky1=float(np.interp(2, y, x)) if y[-1] > 2 else None); print(f, out[f], flush=True)
    json.dump(out, open(HERE+"/pen_edge.json", "w"), indent=0)
