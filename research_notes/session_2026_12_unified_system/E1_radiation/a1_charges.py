"""Charges (a^4 rho/hbar) of quanta of phi, chi, gravitons made by contraction, well and bounce. Independent of E_b and c_r: only the
well enters. Sensitivity to start depth, grid, width of the smoothed edge of F and delta. Waves start at k/a = depth * (largest rate)."""
from multiprocessing import Pool
from e1lib import *

ex = np.arange(-32, 18) / 16
B = Bounce()


def job(a):
    e, mode, d, *rest = a
    k = 10.0**e
    if mode in ("chi", "tensor"):   # a deep start matters only for short waves (error ~ depth^-2 in the number, k^4 in the energy)
        d = d * (0.3 if k < 0.3 else 1.0 if k < 3 else 3.0)
    try:
        return B.number(k, mode, d, *rest)
    except RuntimeError:
        return None


if __name__ == "__main__":
    out = {"log10_k": ex.tolist(), "phase": B.phase, "N_turnaround_to_bounce": B.N_b}
    cases = [("phi_cuscuton_100", 1, ("cuscuton", 100.0)), ("phi_cuscuton_250", 1, ("cuscuton", 250.0)), ("phi_test_100", 1, ("test", 100.0)),
             ("graviton_300", 2, ("tensor", 300.0)), ("graviton_600", 2, ("tensor", 600.0)),
             ("chi_w2_300", 1, ("chi", 300.0, 0.0107, 2.0)), ("chi_w2_150", 1, ("chi", 150.0, 0.0107, 2.0)), ("chi_w2_d0", 1, ("chi", 150.0, 0.0, 2.0)), ("chi_w2_d0.02", 1, ("chi", 150.0, 0.02, 2.0)),
             ("chi_w1", 1, ("chi", 150.0, 0.0107, 1.0)), ("chi_w1.5", 1, ("chi", 150.0, 0.0107, 1.5)), ("chi_w2.5", 1, ("chi", 150.0, 0.0107, 2.5)), ("chi_w3", 1, ("chi", 150.0, 0.0107, 3.0)), ("chi_as_published", 1, ("chi", 150.0, 0.0107, 0.0))]
    with Pool(2) as p:
        for name, pol, a in cases:
            r = p.map(job, [(e, *a) for e in ex], 1)
            ok = [i for i, x in enumerate(r) if x is not None]
            n = np.array([r[i][0] for i in ok])
            c, q = charge(ex[ok], n)
            c2, _ = charge(ex[ok][::2], n[::2])
            out[name] = {"charge": pol * c, "charge_half_grid": pol * c2, "points": len(ok), "det_err": max(abs(r[i][1] - 1) for i in ok), "peak_k_energy": 10**float(ex[ok][int(np.argmax(q))]),
                         "edges_over_peak": [float(q[0] / q.max()), float(q[-1] / q.max())], "k_first": 10**float(ex[ok][0]), "n": [float("%.5g" % x) for x in n]}
            print(name, {k: v for k, v in out[name].items() if k != "n"}, flush=True)
            save("a1_charges.json", out)
