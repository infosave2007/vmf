"""Common tools of block E1: author's V4-V8 modules at another E_b, c_r, well shape, with quanta as extra radiation.

The clone is read-only. Module globals and default arguments are replaced in memory only.
CUSCUTON_VERIF may point to another copy of the verification folder.
"""
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ.get("CUSCUTON_VERIF", "/home/user/infosave2007/cuscuton-cycles/verification"))
import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
import research_lqc_cuscuton_v4_hot_big_bang as v4  # noqa: E402
import research_lqc_cuscuton_v6_full_cycle as v6  # noqa: E402
import research_lqc_cuscuton_v7_origin_structure as v7  # noqa: E402
import research_lqc_cuscuton_v8_data_comparison as v8  # noqa: E402
from cuscuton_common import cuscuton_frame_norm, cuscuton_frame_rates  # noqa: E402

HERE = Path(__file__).resolve().parent
MPL, MSTAR, EB0 = v6.M_PL_GEV, v4.M_STAR_MAX_GEV, 2.2e16
R3 = math.sqrt(3)
PER = v8.DNEFF_PER_RATIO
KF0 = v7.kinetic_factor
SIM_DEF = v4.simulate_hbb_cycles.__defaults__
NAMES = v4.simulate_hbb_cycles.__code__.co_varnames[:len(SIM_DEF)]
SAVED = dict(E=v4.E_B_BENCH_GEV, T=v4.RHO_DE_TARGET, VD=v4.V_DE_BENCH, FM=v4.F_MAT_BENCH, P=v6.POTENTIAL, C=v6.C_GAM_R, H=v7.HBAR, W=v7.WELL)


def smooth_b(phi, delta, width=2.0):
    """b, b' of V7 with the edge at phi=40 brought to zero with zero b'' over width before 40 (check_V7_chi_quanta)."""
    f = phi % v7.PERIOD
    b, bp, _ = KF0(phi, delta)
    if width <= 0 or f <= v7.PERIOD - width:
        return b, bp
    x = (v7.PERIOD - f) / width
    s, sp = x**3 * (10 - 15 * x + 6 * x * x), -30 * x**2 * (1 - x)**2 / width
    return b * s, bp * s + b * sp


def smooth_b3(phi, delta, width=2.0, h=1e-4):
    b, bp = smooth_b(phi, delta, width)
    if abs(phi % v7.PERIOD - v7.PERIOD) < 2 * h or phi % v7.PERIOD < 2 * h:
        return b, bp, 0.0
    return b, bp, (smooth_b(phi + h, delta, width)[1] - smooth_b(phi - h, delta, width)[1]) / (2 * h)


@contextmanager
def point(E_b, c_r, V_DE=None, f_mat=None, alpha=1100.0, V_ek=0.25, c_de=1.3, smooth=True):
    """All modules at this point. V_DE, f_mat may be set later through the yielded function."""
    d = dict(zip(NAMES, SIM_DEF))
    d.update(E_b_ref_GeV=E_b, c_gam_r=c_r, alpha=alpha, V_ek=V_ek, c_de=c_de)

    def put(V, f):
        d.update(V_DE=V, f_mat=f)
        v4.simulate_hbb_cycles.__defaults__ = tuple(d[n] for n in NAMES)
        v4.V_DE_BENCH, v4.F_MAT_BENCH = V, f
        v6.POTENTIAL = v4.make_periodic_hbb_potential(V_DE=V, alpha=alpha, V_ek=V_ek, c_de=c_de)
    try:
        v4.E_B_BENCH_GEV, v4.RHO_DE_TARGET = E_b, v4.RHO_DE_OBS_GEV4 / E_b**4
        v6.C_GAM_R, v7.HBAR, v7.WELL = c_r, (E_b / MPL)**4, alpha / 2
        if smooth:
            v7.kinetic_factor = smooth_b3
        put(V_DE or SAVED["VD"] * (EB0 / E_b)**4, f_mat or SAVED["FM"])
        yield put
    finally:
        v4.simulate_hbb_cycles.__defaults__ = SIM_DEF
        v4.E_B_BENCH_GEV, v4.RHO_DE_TARGET, v4.V_DE_BENCH, v4.F_MAT_BENCH = SAVED["E"], SAVED["T"], SAVED["VD"], SAVED["FM"]
        v6.POTENTIAL, v6.C_GAM_R, v7.HBAR, v7.WELL, v7.kinetic_factor = SAVED["P"], SAVED["C"], SAVED["H"], SAVED["W"], KF0


def calibrate(put, E_b, c_r, phase, charge_rho=0.0, guess=None, tol=1e-6):
    """calibrate_hbb of V4; with charge_rho>0 the cycle starts at the settled phase with that extra radiation at the bounce."""
    V, f = guess or (v4.V_DE_BENCH, v4.F_MAT_BENCH)
    zt = v4.Z_EQ_TARGET
    for _ in range(25):
        put(V, f)
        if charge_rho > 0:
            run = v4.simulate_hbb_cycles(n_cycles=1, phi0_shift=phase, rho_r0=charge_rho, extract_w0_wa=True)
        else:
            run = v4.simulate_hbb_cycles(n_cycles=2, phi0_shift=phase, extract_w0_wa=True)
        if not run["closed"]:
            raise RuntimeError(f"not closed {E_b} {c_r} {run['fail_stage']}")
        r = run["cycles"][-1]
        if r["rho_phi_today"] is None:
            raise v4.NoDarkEnergyToday(f"{E_b} {c_r}")
        rho, z = r["rho_phi_today"] / v4.RHO_DE_TARGET, (1 + r["z_eq_est"]) / (1 + zt)
        if max(abs(rho - 1), abs(z - 1)) < tol:
            return V, f, r
        V /= rho
        f /= z**0.75 * rho**0.25
    raise RuntimeError(f"no convergence {E_b} {c_r}")


def reference(r):
    H0 = math.sqrt(r["x_today"] * (1 - r["x_today"]) / 3)
    return {"x_s": r["x_s"], "phi": r["phi_bounce_mod_P"], "N_today": r["N_today"], "dN": r["dN_total"], "k0": H0 * math.exp(r["N_today"])}


# ---------------------------------------------------------------- quanta
class Bounce:
    """Contraction, well and bounce with phi as the clock: ln v, u, N; H = tanh u/(cosh u sqrt3), u = ln tan(p/2), rho = sin^2 p,
    u = -infinity at the turnaround, 0 at the bounce, +infinity in the late kination (keeps small densities accurate on both sides).

    Fluids and dark energy are negligible here. Starting far up the slope on the slow branch p = (sqrt3/2) v/(dln v/dphi) gives the settled phase itself: no phase is put in.
    A run backwards from the bounce is unstable (u comes out as a small difference), so the run goes forward only."""

    def __init__(self, alpha=1100.0, V_ek=0.25, reach=11.0, slope=160.0):
        self.a, self.Ve = alpha, V_ek
        p0 = -40 / math.pi * math.asin(math.sqrt(min(slope / alpha, 0.9)))
        lv = 0.5 * math.log(-2 * self.V(p0)[0])
        y0 = [lv, lv + math.log(R3 / 2 / (self.V(p0)[1] / self.V(p0)[0])), 0.0]
        self.sol = solve_ivp(lambda f, y: self.rates(f, y), (p0, 32.0), y0, method="DOP853", rtol=1e-12, atol=1e-12, dense_output=True,
                             events=[lambda _f, y: y[1], self._far(reach)])
        self.phase, self.N_b = float(self.sol.t_events[0][0]), float(self.sol.y_events[0][0][2])

    @staticmethod
    def _far(reach):
        stop = lambda _f, y: y[2] - reach  # noqa: E731
        stop.terminal, stop.direction = True, 1
        return stop

    def V(self, p):
        w = math.pi / 40
        s = self.a * math.sin(w * p)**2
        if s > 700:
            return 0.0, 0.0, 0.0
        e, a1, a2 = -self.Ve * math.exp(-s), self.a * w * math.sin(2 * w * p), 2 * self.a * w * w * math.cos(2 * w * p)
        return e, -e * a1, e * (a1 * a1 - a2)

    def rates(self, f, y):
        v, H = math.exp(y[0]), self.hub(f, y)
        return [-3 * H / v - self.V(f)[1] / v**2, R3 / 2 * v * math.cosh(y[1]) if y[1] < 1 else R3 / 2 * v / math.sqrt(v * v / 2 + self.V(f)[0]), H / v]

    def hub(self, f, y):
        """H from u before the bounce and just after it, from the density later: each is the stable choice on its side."""
        if y[1] < 1:
            return math.tanh(y[1]) / math.cosh(y[1]) / R3
        rho = math.exp(2 * y[0]) / 2 + self.V(f)[0]
        return math.sqrt(rho * (1 - rho) / 3)

    def number(self, k, mode, depth, delta=0.0, width=2.0):
        """Occupation |beta|^2 of vacuum waves with k/a=k at the bounce; determinant of the canonical transfer."""
        k = k * math.exp(self.N_b)

        def quiet(f, y):
            v, kp = math.exp(y[0]), k * math.exp(-y[2])
            rate = max(v, math.sqrt(abs(self.V(f)[2])))
            if mode == "chi" and f < self.phase:
                rate = max(rate, abs(smooth_b(f, delta, width)[1]) * v)
            return kp > depth * rate
        T, Y = self.sol.t, self.sol.y.T
        i0 = next((i for i in range(len(T)) if not quiet(T[i], Y[i])), 0) - 1
        i1 = next((i for i in range(len(T)) if T[i] > self.phase + 2 and quiet(T[i], Y[i])), None)
        if i0 < 0 or i1 is None:
            raise RuntimeError(f"background too short, k={k}")
        y0 = Y[i0]
        if mode == "cuscuton":
            def rates(f, y, Y):
                v = math.exp(y[0])
                a = [q / v for q in cuscuton_frame_rates(self.hub(f, y), (k * math.exp(-y[2]))**2, v, self.V(f)[1])]
                return [a[0] * Y[0] + a[1] * Y[2], a[0] * Y[1] + a[1] * Y[3], a[2] * Y[0] + a[3] * Y[2], a[2] * Y[1] + a[3] * Y[3]]
            norm = lambda y: np.diag(cuscuton_frame_norm((k * math.exp(-y[2]))**2, math.exp(y[0]), math.exp(3 * y[2])))  # noqa: E731
        else:
            def rates(f, y, Y):
                v, a3 = math.exp(y[0]), math.exp(3 * y[2])
                m2 = self.V(f)[2] if mode == "test" else 0.0
                g = smooth_b(f, delta, width)[1] if mode == "chi" and f < self.phase else 0.0   # variables sqrt(F) chi, a^3 sqrt(F) chidot
                w = -a3 * ((k * math.exp(-y[2]))**2 + m2) / v
                return [g * Y[0] + Y[2] / a3 / v, g * Y[1] + Y[3] / a3 / v, w * Y[0] - g * Y[2], w * Y[1] - g * Y[3]]
            norm = lambda y: np.diag([math.sqrt(k) * math.exp(y[2]), math.exp(-y[2]) / math.sqrt(k)])  # noqa: E731
        # a vacuum wave: columns are its real and imaginary parts, scaled to order one
        M0 = np.linalg.inv(norm(y0))
        sc = np.abs(M0).max(axis=1)
        r = solve_ivp(lambda f, s: [*self.rates(f, s[:3]), *rates(f, s[:3], s[3:])], (T[i0], T[i1]), [*y0, *M0.ravel()],
                      method="DOP853", rtol=1e-10, atol=[1e-13, 1e-13, 1e-13, *([1e-12 * sc[0]] * 2), *([1e-12 * sc[1]] * 2)])
        M = norm(r.y[:3, -1]) @ r.y[3:, -1].reshape(2, 2)
        return (float((M * M).sum()) - 2) / 4, float(np.linalg.det(M))


def charge(ex, n):
    """a^4 rho/hbar of one real degree of freedom, a=1 at the bounce."""
    q = np.array([10**(4 * e) * m for e, m in zip(ex, n)]) / (2 * math.pi**2)
    return float(np.trapezoid(q, np.array(ex) * math.log(10))), q


def gw_floor(E_b, slope):
    """Lower T_reh of V4 section 2 (conditional, postulated spectrum)."""
    H_b = E_b**2 / (math.sqrt(12) * MPL)
    cH = math.sqrt(math.pi**2 * v4.G_STAR_REH / 90)
    f = lambda lt: v4.gw_energy_estimate(H_b, cH * math.exp(2 * lt) / MPL, slope)[1] / (5.6e-6 * 0.3) - 1  # noqa: E731
    top = math.log(math.sqrt(H_b * MPL / cH)) - 1e-10
    return math.exp(brentq(f, 0.0, top)) if f(0.0) > 0 else 1.0


def solve(E_b, c_r, C, put, phase, guess=None):
    """Two refits (without and with quanta) and all V4 numbers. C = dict of charges in units of hbar."""
    hb = (E_b / MPL)**4
    V, f, r0 = calibrate(put, E_b, c_r, phase, guess=guess)
    ref0 = reference(r0)
    thermal = v8.radiation_charge(ref0, 0.0)
    total = sum(C.values())
    V1, f1, r1 = calibrate(put, E_b, c_r, phase, hb * total, guess=(V, f))
    ref = reference(r1)
    dn = {n: hb * c / thermal * PER for n, c in C.items()}
    H_b = E_b**2 / (math.sqrt(12) * MPL)
    out = {"E_b_GeV": E_b, "c_gam_r": c_r, "V_DE_over_rho_c": V1, "f_mat": f1, "V_DE_without_quanta": V, "f_mat_without_quanta": f,
           "T_reh_GeV": r1["T_reh_GeV"], "T_reh_without_quanta": r0["T_reh_GeV"], "T_peak_GeV": r0["T_peak_GeV"], "T_peak_over_ceiling": r0["T_peak_GeV"] / (0.2 * MSTAR),
           "H_b_GeV": H_b, "Mstar_over_Hb": MSTAR / H_b, "z_eq": r1["z_eq_est"], "rho_de_over_target": r1["rho_phi_today"] / v4.RHO_DE_TARGET,
           "N_kination": r1["N_kination"], "N_radiation": r1["N_radiation"], "N_matter": r1["N_matter"], "N_DE": r1["N_dark_energy"], "dN_total": r1["dN_total"], "N_today": r1["N_today"],
           "w0": r1["w0"], "wa": r1["wa"], "w0_without_quanta": r0["w0"], "phi_bounce_next": r1["phi_bounce_mod_P"], "phi_reh": r1["phi_freeze_mod_P"], "phase_error": abs(r1["phi_bounce_mod_P"] - phase),
           "thermal_charge": thermal, "quanta_over_thermal": hb * total / thermal, "dNeff": dn, "dNeff_total": sum(dn.values()),
           "T_reh_floor_GW": [gw_floor(E_b, 3.0), gw_floor(E_b, 1.0)], "h": math.sqrt(r1["x_today"] / 3) * E_b**2 / MPL * v7.GEV_IN_INV_MPC * 2997.92458, "k0_over_bounce_unit": ref["k0"]}
    out["V4_ok"] = bool(out["N_matter"] > 5 and out["N_DE"] > 1 and out["T_peak_over_ceiling"] < 1 and out["Mstar_over_Hb"] > 1 and out["T_reh_GeV"] > max(out["T_reh_floor_GW"]) and out["phase_error"] < 1e-6)
    return out, ref


def spectrum(ref, out, bracket=(0.0, 0.03)):
    """delta for n_s, P_chi, g of V7 on the settled background of ref, with the smoothed F."""
    model = v7.Background(ref)
    trace, end = model.full()
    pivot = v7.K_PIVOT / (out["h"] / 2997.92458) * ref["k0"]
    P = lambda q, d: v7.chi_power(pivot * math.exp(q), d, trace, end, model)[1]  # noqa: E731
    tilt = lambda d: 1 + math.log(P(1.0, d) / P(-1.0, d)) / 2  # noqa: E731
    n0 = tilt(0.0)
    delta = brentq(lambda d: tilt(d) - v7.N_S, *bracket, xtol=2e-6)
    p = P(0.0, delta)
    q = out["quanta_over_thermal"]
    out["phi_frozen"] = float(next(y[0] for br, sg, y in trace if sg > 0 and y[5] > 40))
    out["phi_today"] = float(next(y[0] for br, sg, y in trace if sg > 0 and y[5] >= ref["N_today"]))
    res = {"delta": delta, "n_s_untuned": n0, "P_chi": p, "g": 4 * (1 + q) * math.sqrt(v7.A_S / p), "g_without_quanta": 4 * math.sqrt(v7.A_S / p), "pivot_over_bounce_unit": pivot}
    span = -math.log(ref["k0"])   # from the horizon of today to k/a = 1 at the bounce
    t = 1 - v7.N_S
    res["chi_rms_all_scales"] = math.sqrt(p * (pivot / ref["k0"])**t * -math.expm1(-t * span) / t)
    res["second_over_first_order"] = res["g"] * res["chi_rms_all_scales"] / 2
    res["f_NL_linear_coupling"], res["f_NL_exponential_coupling"] = -10 / 3, 10 / 3 * q
    return res, (model, trace, end, pivot)


def save(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=1, default=float) + "\n")
