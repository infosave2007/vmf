"""Largest alpha that passes item 3 with the literal friction and a septic step, background at alpha=1e-24 (his: 1e-20); and the exact alpha limits from T_dec."""
from w3_grid import *
def Tdec(al, m):
    T = 1.
    for _ in range(60): g = 10.75 if T < .1 else 106.75 if T > 100 else 61.75; T = math.sqrt(al*m*E0**2/MPL*MPL)*(90/math.pi**2/g)**.25
    return T
def job(m):
    U, I = solve_C(m, 1e-24); N = Noise(U, I); f = lambda q: math.log(N.rms(10**q, kind="septic")["total"]/.05); a = brentq(f, -30, -18, xtol=.01); lo = brentq(lambda q: math.log(Tdec(10**q, m)/5e-3), -40, 0)
    return dict(m=m, alpha_max=10**a, alpha_5MeV=10**lo, decades=a-lo)
if __name__ == "__main__":
    with Pool(2) as p: out = p.map(job, (1e-14, 1e-13, 1e-12, 1e-11))
    print(out); json.dump(out, open("w9_window.json", "w"), indent=1, default=float)
