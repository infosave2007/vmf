"""Largest mass that keeps the vacuum spread of chi_0 below 5 percent with the phi quanta included, tightest fit (Pantheon+, delta0=1). Extra check, added after the result of d5b was known."""
from d5b_consequence import *
if __name__ == "__main__":
    out = [one((m, "extra", 1e-21), 1.22, "pd_pantheonplus_d1") for m in (2e-15, 5e-15)]; json.dump(out, open(os.path.join(D3, "d5d_lowmass.json"), "w"), indent=0, default=float)
    for o in out: print(o["m_GeV"], [round(o[n]["spread_vacuum"], 4) for n in ("without", "with")], [round(o[n]["P"], 3) for n in ("without", "with")], flush=True)
