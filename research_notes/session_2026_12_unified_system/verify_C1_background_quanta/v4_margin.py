"""Smallest total charge that closes whole cycles (not only the release of phi), m=1e-15 and 1e-13, alpha=1e-20; tight shapes at m=1e-15."""
from joint import *
from multiprocessing import Pool
def closes(a):
    f, m, x = a
    try:
        P, U, I, _ = background(FITS[f], m, 1e-20, x*HB, 51., tol=1e-6); c = chain(U, I, 3); return a, P, "trap" not in c
    except Exception as e: return a, None, repr(e)[:80]
J = [("pd_pantheonplus_d03", 1e-15, x) for x in (.045, .05, .054, .0565, .06, .07)]+[("pd_dovekie_d03", 1e-15, x) for x in (.045, .05, .0565)]+[("pd_dovekie_d1", 1e-15, x) for x in (.02, .028, .0309, .034)]+[("pd_d1", 1e-15, x) for x in (.012, .0309)]+[("pd_pantheonplus_d03", 1e-13, x) for x in (.012, .02, .0309, .045)]+[("pd_pantheonplus_d03", 1e-14, x) for x in (.0309, .045, .055)]
if __name__ == "__main__":
    out = []
    with Pool(1) as p:
        for r in p.imap(closes, J): out.append(r); print(r, flush=True); json.dump(out, open("v4_margin.json", "w"), indent=0)
