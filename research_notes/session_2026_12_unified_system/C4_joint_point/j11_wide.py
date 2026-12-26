"""Wider window of the mass switch-off (31.2 to 34 instead of 31.5 to 33) with everything else as in the main functions: edge of item 3 for the five tight fits. A choice made after the narrow window of the main functions was known."""
from jlib import *
if __name__ == "__main__":
    out = []
    for m in (1e-14, 3e-14, 1e-13, 3.9e-13):
        for f in ("pd_d1", "pd_pantheonplus_d1", "pd_desy5_d1") if m > 2e-14 else ("pd_d1",):
            U, I, o, r = bg(m, 2e-24, f, extra=dict(off=(31.2, 34.)), full=False); N = Noise(U, I, r["delta"], r["N1"]); l5, st, up = strip(m); e = aedge(N, "m", "quintic"); out.append(dict(m=m, fit=f, alpha_item3=e, decades_literal=e and math.log10(e/l5), decades_strict=e and math.log10(e/st), vacuum=N.total(1e-20, "closed", "quintic")["vacuum"], cycles=sum(x != "trap" for x in chain(U, I)))); print(out[-1], flush=True); save("j11_wide.json", slim(out))
