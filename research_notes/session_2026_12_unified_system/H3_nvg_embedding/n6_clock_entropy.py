#!/usr/bin/env python3
"""N6. Clock Psi through a full V4 cycle and the entropy recurrence with V4 numbers."""
import json, math, os, sys
sys.dont_write_bytecode = True; os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np, sympy as sp
sys.path.insert(0, "/home/user/infosave2007/cuscuton-cycles/verification")
import research_lqc_cuscuton_v7_origin_structure as v7, research_lqc_cuscuton_v6_full_cycle as v6
ref = v6.reference_cycle(); M = v7.Background(ref); XS = ref["x_s"]; o = {}
# analytic: U=-x^2-2d xs(1-e^{-x/xs}), dPsi=U_x dx/theta, theta=sqrt(3x(1-x)); per cycle 2*(int_0^1 2x/theta + int 2d e/theta)
x = sp.symbols("x", positive=True)
main = 2*sp.integrate(2*x/sp.sqrt(3*x*(1-x)), (x, 0, 1)); o["DeltaPsi_main_symbolic"] = str(sp.simplify(main)); o["DeltaPsi_main"] = float(main)
o["DeltaPsi_screening_part"] = 4/math.sqrt(3)*math.sqrt(math.pi*XS)
# numeric along the V4 cycle: Psidot=(2x+2d e)(rho+p)/(1+2d e)
tot = {"min": 1e99}; parts = []
def extra(s, b, W, wd):
    r = s[1]**2+4*b["rr"]/3+b["rm"]; X = b["rho"]; X = v6.invert_screened_rho_to_x(X, 1.0, XS); e = math.exp(-X/XS) if X < 700*XS else 0.0
    q = (2*X+2*e)*r/(1+2*e); tot["min"] = min(tot["min"], q); return [q, 1.0]
def step(y, br, stop, d, sign=1.0, **k):
    z, _ = M.run(np.array([*y, 0.0, 0.0]), br, stop, d, sign, extra, (1e-14, 1e-3), **k); parts.append([br, sign, float(z[6]), float(z[7]), float(z[5])]); return z[:6]
V, _ = v6.POTENTIAL(ref["phi"]); y = np.array([ref["phi"], math.sqrt(2*(1+2*XS-V)), 0, 0, 0, 0])
y = step(y, "bounce", lambda _s, b: b["rho"]-0.9, -1); y[2:4] = np.log(y[2:4])
y = step(y, "density", lambda _s, b: 1.0 if b["V"] >= 0 else b["rho"]+0.1*b["V"], -1); y[4] = H = M.background(y, "density")["H"]
y = step(y, "hubble", lambda s, _b: s[4]/H+1, -1, H_in=H)
y = step(y, "density", lambda _s, b: b["rho"]-0.9, 1, -1.0); y[4] = M.background(y, "density", -1.0)["H"]; y[2:4] = np.exp(y[2:4])
y = step(y, "bounce", lambda s, _b: s[4], 1, -1.0)
num = sum(p[2] for p in parts)
o["numeric"] = {"DeltaPsi_per_cycle": num, "relative_to_2pi/sqrt3": num/(2*math.pi/math.sqrt(3))-1, "min_Psidot": tot["min"], "branches_[name,sign,dPsi,time,N]": parts, "duration_per_cycle_Gyr": sum(p[3] for p in parts)*2.435e18/2.2e16**2*6.582119569e-25/3.15576e16}
after = lambda X: 2*(4/(3*math.sqrt(3))*X**1.5)       # part of the advance left for both branches below X, small X
o["share_of_clock_advance_with_x_below"] = {"reheating x=8.9e-22": after(8.9e-22)/float(main), "today x0": (after(1.5824e-112)+o["DeltaPsi_screening_part"])/float(main)}
o["today_rate_over_bounce_rate"] = 2*1.5824e-112*0.31*1.5824e-112/(2*2)      # 2x(rho+p); at bounce rho+p=phidot^2=2
o["statement"] = "monotone at bounce, turnaround and between; no second time derivative of Psi (V9); total advance per cycle fixed by the law alone, independent of matter content"
# entropy recurrence
dN = 72.6770075; g = math.exp(-3*dN); VH = 4/3*math.pi*(4426*3.0857e24)**3; S0 = 2891*VH
rrp, rrb = 3.124692852572516e-08, 4.2573872141041097e-134
cyc = json.load(open("/home/user/infosave2007/cuscuton-cycles/verification/research_lqc_cuscuton_v4_hot_big_bang.json"))
runs = cyc["section1_hot_big_bang_attractor"]["benchmark_5cycle_runs"] if "section1_hot_big_bang_attractor" in cyc else next(v for v in cyc.values() if isinstance(v, dict) and "benchmark_5cycle_runs" in v)["benchmark_5cycle_runs"]
s = [r["rho_r_peak"]**0.75*math.exp(3*r["dN_at_rho_r_peak"]) for r in runs]; S = 0.0; seq = []
for r, d in zip(runs, s): S = math.exp(-3*r["dN_total"])*S+d; seq.append(S)
o["entropy"] = {"gamma=exp(-3dN)": g, "form": "S_n = gamma S_(n-1) + Delta S, S per volume of fixed physical size at the same phase", "S_n_relative_units": seq, "spread_of_DeltaS_cycles2-5": max(s[1:])/min(s[1:])-1,
  "S_star/DeltaS-1": g/(1-g), "entropy_in_Hubble_volume_today_kB": S0, "from_previous_cycle_in_it_kB": S0*g, "one_old_quantum_per_Hubble_volumes": 3.6/(S0*g), "coarse_black_hole_entropy_1e104_from_memory_times_gamma": 1e104*g,
  "old_radiation_entropy_density_at_next_bounce_over_new": (rrb/rrp)**0.75, "comoving_form": "S_com,n = S_com,(n-1) + Delta S exp(3 dN n): grows without bound, Tolman; no conflict because space is flat and infinite",
  "fibre_loop_gamma_needed": [0.88, 0.9995], "fibre_loop_gamma_ratio": 0.88/g}
o["other_lines"] = {"nuclear": {"n0_energy_density_over_rho_c": 0.16*0.939*0.19732698**3/2.2e16**4, "P_at_n0_MeV_fm3": 18.7236, "E/A_error_MeV": 124.3175+16}, 
  "qdeco": {"cuscuton_background_effect_in_lab_x0": 1.5824e-112}}
Path(__file__).with_suffix(".json").write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))
