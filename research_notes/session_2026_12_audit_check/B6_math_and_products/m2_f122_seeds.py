#!/usr/bin/env python3
"""B6 6.5: rerun the f122 inverse-echo test with other seeds. Imports repo functions read-only (python -B),
replicates main() lines 115-133 for each seed; never calls main(), writes nothing into verification/."""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "verification"))
import nvg_frontier122_math_inverse_spectral_echo_reconstruction_audit as f122

m_bh, a_bh = 4.80, 0.88
df_true = f122._kerr_hayward_echo_comb_hz(m_bh, a_bh, f122.ELL_TRUE_KM)
f_clean = np.arange(1, 9, dtype=float) * df_true

def one(seed):
    rng = np.random.default_rng(seed)
    f1 = f_clean * (1.0 + rng.normal(0.0, 0.01, size=8))
    f5 = f_clean * (1.0 + rng.normal(0.0, 0.05, size=8))
    res = {"seed": int(seed)}
    try:
        e1 = f122._inverse_reconstruct_ell(f1, m_bh, a_bh)["rel_error_pct"]
        e5 = f122._inverse_reconstruct_ell(f5, m_bh, a_bh)["rel_error_pct"]
        res.update(err1=e1, err5=e5, gate=bool(e1 < 1.0 and e5 < 3.0), failed=False)
    except Exception as exc:  # brentq bracket failure etc.
        res.update(err1=None, err5=None, gate=False, failed=True, exc=repr(exc)[:120])
    return res

orig = one(20261208)
seeds = list(range(1, 201))  # 200 other seeds
rows = [one(s) for s in seeds]
ok = [r for r in rows if not r["failed"]]
e1 = np.array([r["err1"] for r in ok]); e5 = np.array([r["err5"] for r in ok])
out = {
    "df_true_Hz": df_true,
    "original_seed_20261208": orig,
    "n_seeds": len(rows), "n_solver_failures": len(rows) - len(ok),
    "gate_G3_pass": int(sum(r["gate"] for r in rows)), "gate_G3_pass_rate": sum(r["gate"] for r in rows) / len(rows),
    "first20_gate_pass": int(sum(r["gate"] for r in rows[:20])),
    "err1pct_noise": {"median": float(np.median(e1)), "p95": float(np.percentile(e1, 95)), "max": float(e1.max())},
    "err5pct_noise": {"median": float(np.median(e5)), "p95": float(np.percentile(e5, 95)), "max": float(e5.max())},
    "frac_seeds_err5_below_original_0.00097pct": float(np.mean(e5 < orig["err5"])),
    "frac_seeds_err1_below_original": float(np.mean(e1 < orig["err1"])),
    "frac_seeds_err5_smaller_than_err1": float(np.mean(e5 < e1)),
    "first20": rows[:20],
}
# sensitivity d ln df / d ln ell and the 'blind' assumption: M and a are given exactly to the inverse solver
h = 1e-4
dln = (np.log(f122._kerr_hayward_echo_comb_hz(m_bh, a_bh, f122.ELL_TRUE_KM * (1 + h))) - np.log(df_true)) / np.log(1 + h)
out["dln_df_dln_ell"] = float(dln)
out["expected_sigma_ell_pct_1pct_noise"] = float(1.0 / np.sqrt(np.sum(np.arange(1, 9) ** 2.0)) * np.sqrt(np.sum(np.arange(1, 9) ** 4.0)) / np.sqrt(np.sum(np.arange(1, 9) ** 2.0)) / dln)
wrongM = {}
for dm in (0.01, 0.05):
    wrongM[f"M+{int(dm*100)}%"] = f122._inverse_reconstruct_ell(f_clean, m_bh * (1 + dm), a_bh)["rel_error_pct"]
for da in (0.02, -0.02):
    try:
        wrongM[f"a{da:+.2f}"] = f122._inverse_reconstruct_ell(f_clean, m_bh, a_bh + da)["rel_error_pct"]
    except Exception as exc:
        wrongM[f"a{da:+.2f}"] = repr(exc)[:100]
out["clean_data_but_wrong_assumed_M_or_a_err_pct"] = wrongM
Path(__file__).with_name("m2_f122_seeds.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "first20"}, indent=2))
