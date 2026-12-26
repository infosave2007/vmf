"""A6. Old chi modes at the reset 24<phi<31, own integration of the linear equation without damping, and the
modulated superhorizon mode over the whole cycle."""
import json
from modes import *
m, phi, _ = settled(X_S); segs, _ = m.cycle(phi)
N_seg = segs[2][1]; D, F = 1.01067240826303, 130.0
def b_of(f):
    if f <= 24: return 0.0, 0.0
    B, B1 = kin_factor(max(f, 31.0000001), D) if f > 31 else (None, None)
    if f > 31: return B, B1
    w = math.pi / PER; L, L1 = D * 550 * math.sin(w * f)**2, D * 550 * w * math.sin(2 * w * f)
    r = (L / F)**16; s = (1 + r)**(-1 / 16); B, B1 = -L * s, -L1 * s / (1 + r)
    x = (f - 24) / 7; S, S1 = x**3 * (10 - 15 * x + 6 * x * x), 30 * x * x * (1 - x)**2 / 7
    return S * B, S * B1 + S1 * B
rows = []
N1 = brentq(lambda N: N_seg.sol(N)[0] - 24.0, 60, N_seg.t[-1])
for r in (0.01, 1.0, 30.0):
    k = r * K0
    def f(N, y):
        b = m.point("N", N, N_seg.sol(N)); _, bp = b_of(b["phi"]); H = b["H"]
        return [y[1], -(3 + b["Hd"] / H**2 + 2 * bp * b["v"] / H) * y[1] - (k * math.exp(-N) / H)**2 * y[0]]
    N, y, lg = N1, np.array([1.0, 0.0]), 0.0
    for stop in np.linspace(N1, N_seg.t[-1], 41)[1:]:
        s = solve_ivp(f, (N, stop), y, method="DOP853", rtol=1e-8, atol=1e-300); y = s.y[:, -1]; q = float(np.abs(y).max()); lg += math.log(q); y = y / q; N = stop
    rows.append({"k_over_k0": r, "ln_gain_to_end_of_expansion": lg}); print(rows[-1], flush=True)
json.dump({"rows": rows, "author": {"0.01": 226.25, "1": 235.39, "30": 234.40}, "remark": "my end point is V/rho=0.3, before the author's end point; the comparison is of order only"}, open("a6_reset.json", "w"), indent=1)
