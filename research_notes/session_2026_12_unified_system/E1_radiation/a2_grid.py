"""Grid of re-solved V4 cycles in (E_b, c_r) with quanta in the background, and the V7 numbers on the same cycles."""
from multiprocessing import Pool
from e1lib import *

A1 = json.load(open(HERE / "a1_charges.json"))
C = {"phi": A1["phi_cuscuton_250"]["charge"], "chi": A1["chi_w2_300"]["charge"], "graviton": A1["graviton_600"]["charge"]}
PHASE = A1["phase"]


def job(a):
    E, c = a
    try:
        with point(E, c) as put:
            o, ref = solve(E, c, C, put, PHASE)
            s, _ = spectrum(ref, o)
            o.update(s)
    except (RuntimeError, ValueError) as e:
        o = {"E_b_GeV": E, "c_gam_r": c, "failed": f"{type(e).__name__}: {str(e)[:150]}"}
    print(E, c, o.get("failed") or [round(float(o[k]), 5) for k in ("T_peak_over_ceiling", "dNeff_total", "g", "delta", "N_DE", "phi_frozen")], flush=True)
    return o


if __name__ == "__main__":
    jobs = []
    for E in (5e15, 7e15, 1e16, 1.3e16, 1.5e16, 1.75e16, 2e16, 2.2e16, 2.5e16):
        cmax = 8.2e-8 * (EB0 / E)**4
        cs = [c for c in (1e-10, 3e-10, 1e-9, 3e-9, 1e-8, 3e-8, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4) if c < cmax]
        jobs += [(E, c) for c in [*cs, 0.97 * cmax, 1.2 * cmax]]
    with Pool(2) as p:
        rows = p.map(job, jobs, 1)
    save("a2_grid.json", {"charges": C, "rows": [{k: (float("%.7g" % v) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]})
