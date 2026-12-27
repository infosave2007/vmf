"""Largest share that may survive at every grid point, for clumps of a given generation, before any simulated share enters."""
from dec import *
if __name__ == "__main__":
    for m in (2, 7, 26, 60, 127, 200, 600, 2000):
        lo = 4.77e-23/m; hi = 1.9e-20*m/2
        for al in np.geomspace(max(lo, 1e-25), hi, 5):
            T = np.geomspace(.1, 1e6, 200); tr = T_rh(m, al); s = "%5g %.1e tG %.1e T %.2g g1 %.2g |" % (m, al, GEVS/al/m, tr, g1(m, al))
            for rho, M in ((1, 1), (.05, 5), (1e-3, 80)):
                for k in ("fast", "slow"):
                    q = np.maximum(left(m, al, rho, M, k, T), 1e-300); s += " " + "/".join("%.0e" % min(1/(.75*tr*np.max(q/L)), 9e9) for L in (L_any(T), L_pion(T, m, .45), L_had(T)))
                s += " |"
            print(s)
