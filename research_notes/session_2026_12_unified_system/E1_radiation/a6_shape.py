"""Q5. Charge of phi against width (alpha) and depth (V_ek) of the well; phase, delta, g, charges and radiation found anew for each shape.
The size s of the region is then a scaling estimate: T_peak ~ E_b c^(1/4), Delta N ~ E_b^4/c, g ~ E_b^-2 from one solved cycle."""
from multiprocessing import Pool
from e1lib import *

ex = np.arange(-24, 19) / 16


def charges(B, delta):
    k = 10.0**ex
    f = lambda m, d, *a: np.array([B.number(q, m, d * (0.3 if q < 0.3 and m != "cuscuton" else 1.0), *a)[0] for q in k])  # noqa: E731
    out, n = {}, f("cuscuton", 150.0)
    out["phi"], q = charge(ex, n)
    I = lambda p: float(np.trapezoid(k**p * n, ex * math.log(10)))  # noqa: E731
    info = {"phi_mean_k": I(4) / I(3), "phi_peak_k": float(k[int(np.argmax(q))]), "phi_edge_over_peak": float(q[-1] / q.max())}
    out["graviton"] = 2 * charge(ex, f("tensor", 300.0))[0]
    out["chi"] = charge(ex, f("chi", 100.0, delta, 2.0))[0]
    return out, info


def scaling_s(T, dN, g, E, c, cap=0.076):
    """Largest box from the three powers; T, dN, g at (E, c)."""
    E1 = E * math.sqrt(g)
    # c_max(E2) = c T^-4 (E/E2)^4, c_min(E2) = c (dN/cap)(E2/E)^4
    A = math.log(T**-4 * cap / dN) + 8 * math.log(E / E1)
    return A / (math.log(3) + 8 * math.log(1.5))


def job(a):
    alpha, Vek = a
    E, c = 2.2e16, 3e-8
    try:
        with point(E, c, alpha=alpha, V_ek=Vek) as put:
            B = Bounce(alpha, Vek)
            zero = dict(phi=1e-9, chi=0.0, graviton=0.0)
            o, ref = solve(E, c, zero, put, B.phase)
            s = None
            for br in ((0.0, 0.03), (-0.1, 0.1), (-0.3, 0.3)):
                try:
                    s, _ = spectrum(ref, o, br)
                    break
                except ValueError:
                    continue
            if s is None:
                s = {"delta": 0.0, "n_s_untuned": None, "P_chi": None, "g_without_quanta": None}
            C, info = charges(B, s["delta"])
            dn = {n: v7.HBAR * q / o["thermal_charge"] * PER for n, q in C.items()}
            r = {"alpha": alpha, "V_ek": Vek, "phase": B.phase, "phase_full_cycle": o["phi_bounce_next"], "contraction_efolds": -B.N_b, **info, "charges": C, "dNeff_at_2.2e16_3e-8": dn,
                 "T_peak_over_ceiling": o["T_peak_over_ceiling"], "thermal_charge": o["thermal_charge"], "N_DE": o["N_DE"], **{k: s[k] for k in ("delta", "n_s_untuned", "P_chi", "g_without_quanta")}}
            if s["g_without_quanta"]:
                r["s_scaling"] = scaling_s(o["T_peak_over_ceiling"], sum(dn.values()), s["g_without_quanta"], E, c)
    except Exception as e:  # noqa: BLE001
        r = {"alpha": alpha, "V_ek": Vek, "failed": f"{type(e).__name__}: {str(e)[:200]}"}
    print(json.dumps(r, default=float), flush=True)
    return r


if __name__ == "__main__":
    jobs = [(1100.0, 0.25), *[(a, 0.25) for a in (400.0, 550.0, 800.0, 1500.0, 2200.0, 4400.0)], *[(1100.0, v) for v in (0.03, 0.1, 0.5, 0.75)]]
    with Pool(1) as p:
        save("a6_shape.json", p.map(job, jobs, 1))
