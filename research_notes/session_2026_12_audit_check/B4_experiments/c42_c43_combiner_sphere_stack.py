#!/usr/bin/env python3
"""Checks 4.2 / 4.3 / 4.5(time domain): uses an unmodified COPY of f75 (reruns/f75_copy.py)."""
import json, math, sys, inspect
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, "reruns")
import f75_copy as f75

out = {}
# ---- 4.2: what the "67-cell combiner" call really is
src = inspect.getsource(f75._part_b_tmatrix_mc)
calls = [l.strip() for l in src.splitlines() if "mc_cell_" in l and "_mc_tolerance_sweep" in l]
out["c42_calls_in_source"] = calls
pb = f75._part_b_tmatrix_mc()
a3 = pb["arch3_slotted_67cell_combiner_PolyYIG"]
out["c42_arch3_PolyYIG"] = {"N_slabs": a3["N_slabs"], "gap_mm": a3["gap_mm"], "baseline": a3["baseline"],
                             "mc_rows": a3["mc_rows"]}
# own single-slab sinc^2 form factor for comparison with C0
lam_eff = f75.LAMBDA0_MM / math.sqrt(15.0)
x = math.pi * 1.5 / lam_eff
out["c42_single_slab_sinc2_for_comparison"] = (math.sin(x) / x) ** 2
# does the layer matrix know about mu?  signature check
out["c42_layer_matrix_signature"] = str(inspect.signature(f75._layer_matrix))
out["c42_stack_response_signature"] = str(inspect.signature(f75._stack_response))

# ---- 4.3a: sphere control.  A magnetised sphere has w_z = 0 too (spins respond only to RF field perp to bias)
sp_iso = f75._sidereal_wind_profile(1/3, 1/3, 1/3, "horizontal_slab_y_East")
sp_h = f75._sidereal_wind_profile(0.5, 0.5, 0.0, "horizontal_slab_y_East")
sp_v = f75._sidereal_wind_profile(0.5, 0.5, 0.0, "vertical_slab_y_North")
yig_h = f75._sidereal_wind_profile(0.371, 0.629, 0.0, "horizontal_slab_y_East")
lz_h = f75._sidereal_wind_profile(0.279, 0.721, 0.0, "horizontal_slab_y_East")
lz_v = f75._sidereal_wind_profile(0.279, 0.721, 0.0, "vertical_slab_y_North")
out["c43_sidereal"] = {"script_isotropic_sphere_w(1/3,1/3,1/3)": sp_iso, "magnetised_sphere_w(1/2,1/2,0)_horizontal": sp_h,
                        "magnetised_sphere_w(1/2,1/2,0)_vertical": sp_v, "YIG_slab_horizontal": yig_h,
                        "LiZn_slab_horizontal": lz_h, "LiZn_slab_vertical": lz_v}
# own closed form for magnetised sphere, bias || North at lat 45, apex dec 48: P = 0.5 (1 - u_N^2)
d, ph = math.radians(48), math.radians(45)
uN_max, uN_min = math.sin(d) * math.cos(ph) + math.cos(d) * math.sin(ph), math.sin(d) * math.cos(ph) - math.cos(d) * math.sin(ph)
pmin, pmax = 0.5 * (1 - uN_max ** 2), 0.5 * (1 - uN_min ** 2)
out["c43_own_closed_form_sphere_horizontal_contrast"] = (pmax - pmin) / (pmax + pmin)

# ---- 4.3b: stack length
gap1 = pb["arch1_open_67slab_bragg_PolyYIG"]["optimal_gap_mm"]
gap2 = pb["arch2_open_5slab_subarray_PolyYIG"]["optimal_gap_mm"]
out["c43_stack_length_mm"] = {
    "arch1_gap_mm": gap1,
    "arch1_67slabs_66gaps": 67 * 1.5 + 66 * gap1,
    "arch1_67slabs_67gaps": 67 * (1.5 + gap1),
    "arch2_gap_mm": gap2,
    "arch2_14modules_of_5_no_intermodule_gap": 14 * (5 * 1.5 + 4 * gap2),
    "paper26_lambda0_half_spacers_67slabs_66gaps": 67 * 1.5 + 66 * (f75.LAMBDA0_MM / 2),
    "zero_gap_67slabs": 67 * 1.5,
    "magnet_L_mm": 300.0, "paper28_stated_target_zone_mm": 100.0, "bore_diameter_mm": 160.0,
    "WR75_narrow_wall_mm_times_67": 67 * 9.525,
}

# ---- 4.5: time-domain nonlinear LLG (independent of the matrix solve), tangential YIG slab
from scipy.integrate import solve_ivp
G = 1.76085963023e11; F = 12.8153e9; W = 2 * math.pi * F; B0 = W / G
ms, dH_T = 0.245, 20e-4
bext = 0.5 * (-ms + math.sqrt(ms * ms + 4 * B0 * B0))
alpha = G * dH_T / (2 * W)
N = np.array([1.0, 0.0, 0.0])
def absorbed_chi(axis, amp=1e-7, t_end=80e-9):
    def rhs(t, m):          # m = M/Ms unit vector; fields in Tesla
        b = np.array([0.0, 0.0, bext]) - N * ms * m
        b[axis] += amp * math.cos(W * t)
        mxb = np.cross(m, b)
        return -G / (1 + alpha ** 2) * (mxb + alpha * np.cross(m, mxb))
    t_eval = np.linspace(t_end - 200 / F, t_end, 200 * 64 + 1)
    s = solve_ivp(rhs, (0, t_end), [0, 0, 1.0], method="DOP853", rtol=1e-11, atol=1e-14, t_eval=t_eval)
    comp = s.y[axis] * ms                 # mu0 M component [T]
    # m = Re[chi a e^{jwt}], chi = chi' - j chi''  ->  chi'' = 2 <m sin wt> / a
    return 2 * np.trapz(comp * np.sin(W * s.t), s.t) / (s.t[-1] - s.t[0]) / amp
cx, cy = absorbed_chi(0), absorbed_chi(1)
out["c45_time_domain_LLG_YIG_tangential"] = {"chi_xx_imag": cx, "chi_yy_imag": cy, "sum": cx + cy,
    "2mu0Ms_over_dH": 2 * ms / dH_T, "rel_dev": (cx + cy) / (2 * ms / dH_T) - 1, "w_y": cy / (cx + cy)}

json.dump(out, open("c42_c43_combiner_sphere_stack.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("c42_arch3_PolyYIG",)}, indent=1))
print("arch3 baseline", a3["baseline"], [ (r["sigma_d_mm"], round(r["mean_retention"],4)) for r in a3["mc_rows"]])
