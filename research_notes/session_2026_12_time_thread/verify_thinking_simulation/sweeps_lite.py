import numpy as np, lindblad_reservoir as L
def score(F, y, binary=False):
    a, b = L.WASH, L.WASH + L.NTR
    f, _ = L.ridge_cv(F[a:b], y[a:b], lams=10.0 ** np.arange(-10, 3, 2), folds=3)
    p, t = f(F[b:]), y[b:]
    if binary: return round(float(np.mean((p > .5) == (t > .5))), 4)
    return round(float(max(0.0, 1 - np.mean((p - t) ** 2) / np.var(t))), 4)
