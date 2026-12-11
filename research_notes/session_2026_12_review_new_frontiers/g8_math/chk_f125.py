"""Reviewer check F125: alpha scan, center robustness, no-Hayward-potential control, standard errors."""
import sys, math, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/user/vmf/research_notes/session_2026_12_review_new_frontiers/g8_math/run")
import numpy as np
import nvg_frontier125_math_2d_magnetic_quantum_chaos_gue_riemann_audit as f
centers=[(0.52,0.37),(0.56,0.41),(0.48,0.34)]
def ens(alpha, cs=centers):
    rs=np.concatenate([f._spacing_ratios(f._build_hayward_sinai_2d(cx,cy,alpha)[0]) for cx,cy in cs])
    return rs.mean(), rs.std()/math.sqrt(len(rs)), len(rs)
for a in (0.0,0.02,0.05,0.10,0.137,0.20,0.25,0.30,0.40):
    m,se,n=ens(a); print(f"alpha={a:.3f}: <r>={m:.4f} +- {se:.4f} (n={n})")
rng=np.random.default_rng(1)
cs2=[(float(rng.uniform(0.35,0.65)),float(rng.uniform(0.25,0.55))) for _ in range(6)]
for a in (0.0,0.137):
    m,se,n=ens(a,cs2); print(f"6 random centers alpha={a}: <r>={m:.4f} +- {se:.4f}")
# Riemann 100 zeros SE
import json
d=json.load(open("run/nvg_frontier120_math_riemann_berry_keating_hayward_spectral_audit_results.json"))
print("Riemann r:",d["riemann_zeta_100_zeros"]["mean_spacing_ratio_r_unfolded"], " approx SE for 98 ratios ~", round(0.25/math.sqrt(98),3))
