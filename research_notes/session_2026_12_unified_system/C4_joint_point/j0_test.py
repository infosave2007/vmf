"""timing and consistency at one point: A_s of the noise chain against the target of the joint fit"""
from jlib import *
import time
t = time.time(); U, I, o, r = bg(1e-14, 1e-20); print("bg", time.time()-t, {k: r[k] for k in ("P", "C", "delta", "r_shift", "A_s_check")}, flush=True)
t = time.time(); N = Noise(U, I, r["delta"], r["N1"]); print("noise", time.time()-t, "A_s", N.As, "k2/T", N.k2/N.T, "law", N.a.law, N.a.phi_bounce, flush=True)
t = time.time()
for l, k in LAWS: q = N.total(1e-20, l, k); print(l, k, q, time.time()-t, flush=True)
t = time.time(); c = chain(U, I, 5); print(c, time.time()-t)
