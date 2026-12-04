#!/usr/bin/env python3
"""C3: held-out test of the Frontier 20/21 fusion-evaporation model on the one published 50Ti-beam
superheavy cross section: 244Pu(50Ti,4n)290Lv (Gates et al. 2024, PRL 133, 172502: 0.44 +0.58/-0.28 pb,
two events; value quoted from memory, not re-checked offline).

The model is used unchanged: _reaction_excitation_curve of verification/nvg_frontier20_z120_synthesis_cross_sections.py
with the single quasi-fission normalisation P_CN,ref calibrated on 249Cf(48Ca,3n)294Og = 500 fb, exactly as
build_result() does.  No parameter is changed.  Validation: the calibration and the 48Ca+248Cm check reproduce the
stored Frontier-20 artefact numbers.
Run: cd /home/user/vmf && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=verification .venv-research/bin/python -B <this file>
"""
import json
import math
import time
from pathlib import Path

import nvg_frontier20_z120_synthesis_cross_sections as f20

OUT = Path(__file__).resolve().parent / "c3_results.json"
t0 = time.time()
og_raw = f20._reaction_excitation_curve("48Ca", 20, 48, "249Cf", 98, 249, p_cn_norm=1.0, use_shell_bf=True)
p_cn = 500.0 / og_raw["peak_sigma_3n_fb"]
lv_ca = f20._reaction_excitation_curve("48Ca", 20, 48, "248Cm", 96, 248, p_cn_norm=p_cn, use_shell_bf=True)
z120 = f20._reaction_excitation_curve("50Ti", 22, 50, "249Cf", 98, 249, p_cn_norm=p_cn, use_shell_bf=True)
lv_ti = f20._reaction_excitation_curve("50Ti", 22, 50, "244Pu", 94, 244, p_cn_norm=p_cn, use_shell_bf=True)

stored = json.loads(Path("verification/nvg_frontier20_z120_synthesis_cross_sections_results.json").read_text())


def find(d, key):
    if isinstance(d, dict):
        for k, v in d.items():
            if k == key:
                return v
            r = find(v, key)
            if r is not None:
                return r
    elif isinstance(d, list):
        for v in d:
            r = find(v, key)
            if r is not None:
                return r
    return None


meas = {"sigma_pb": 0.44, "plus_pb": 0.58, "minus_pb": 0.28, "E_star_MeV_approx": 42.0,
        "source": "Gates et al. 2024 PRL 133 172502 (LBNL 88-inch, BGS+FIONA), 2 events of 290Lv; quoted from memory"}


def curve_at(c, es, ch):
    rows = c["excitation_curve"]
    best = min(rows, key=lambda r: abs(r["E_star_MeV"] - es))
    return best[f"sigma_{ch}_fb"]


pred_peak_4n_pb = lv_ti["peak_sigma_4n_fb"] / 1000.0
pred_42_4n_pb = curve_at(lv_ti, 42.0, "4n") / 1000.0
# log-space z with the asymmetric (68%) measurement interval
lo, hi = meas["sigma_pb"] - meas["minus_pb"], meas["sigma_pb"] + meas["plus_pb"]
s_up = math.log10(hi / meas["sigma_pb"]); s_dn = math.log10(meas["sigma_pb"] / lo)
def zlog(pred):
    d = math.log10(pred / meas["sigma_pb"])
    return d / (s_up if d > 0 else s_dn)

# ratio test: the model's Ti/Ca suppression for Lv vs measured Ti/Ca (48Ca+248Cm 293Lv 3n ~ 3.3 pb, Oganessian; from memory)
res = {
    "declared_before_compute": "Pass if the model's 244Pu(50Ti,4n) peak lies inside the measured 68% interval [0.16, 1.02] pb; "
                               "adverse if outside by more than a factor 3 (|log10 ratio| > 0.48). No parameter is changed.",
    "P_CN_ref": p_cn,
    "validation": {
        "P_CN_ref_stored": find(stored, "calibrated_quasifission_norm_P_CN_ref"),
        "Og294_3n_fb_recomputed": f20._reaction_excitation_curve("48Ca", 20, 48, "249Cf", 98, 249, p_cn_norm=p_cn)["peak_sigma_3n_fb"],
        "Lv293_48Ca_248Cm_3n_pb_model": lv_ca["peak_sigma_3n_fb"] / 1000.0,
        "Lv_48Ca_248Cm_4n_pb_model": lv_ca["peak_sigma_4n_fb"] / 1000.0,
        "Z120_50Ti_249Cf_opt_fb_recomputed": z120["peak_sigma_opt_fb"],
        "Z120_stored_text_fb": 138.5,
    },
    "Lv_50Ti_244Pu": {k: lv_ti[k] for k in ("reaction", "Q_value_MeV", "B_Bass_MeV", "E_star_at_Bass_MeV", "z_eff", "optimal_channel",
                                            "optimal_E_star_MeV", "optimal_E_lab_MeV", "peak_sigma_3n_fb", "peak_sigma_4n_fb")},
    "Lv_50Ti_244Pu_curve": lv_ti["excitation_curve"],
    "measurement": meas,
    "pred_4n_peak_pb": pred_peak_4n_pb,
    "pred_4n_at_Estar42_pb": pred_42_4n_pb,
    "ratio_pred_peak_over_meas": pred_peak_4n_pb / meas["sigma_pb"],
    "z_log_peak": zlog(pred_peak_4n_pb),
    "z_log_at42": zlog(max(pred_42_4n_pb, 1e-12)),
    "Ti_over_Ca_suppression_Lv_model": (lv_ti["peak_sigma_4n_fb"]) / max(lv_ca["peak_sigma_opt_fb"], 1e-30),
    "Z120_over_Lv_Ti_model": z120["peak_sigma_opt_fb"] / lv_ti["peak_sigma_opt_fb"],
    "Z120_rescaled_by_Lv_miss_fb": z120["peak_sigma_opt_fb"] * meas["sigma_pb"] / pred_peak_4n_pb,
    "TASCA_upper_limit_Z120_fb": {"value": 200.0, "source": "Khuyagbaatar et al. 2020 PRC 102 064602, 50Ti+249Cf (from memory)"},
    "wall_s": time.time() - t0,
}
inside = lo <= pred_peak_4n_pb <= hi
res["verdict"] = ("PASS: inside 68% interval" if inside else
                  ("ADVERSE: outside by > factor 3" if abs(math.log10(pred_peak_4n_pb / meas["sigma_pb"])) > 0.48 else "TENSION: outside 68%, within factor 3"))
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k not in ("Lv_50Ti_244Pu_curve",)}, indent=1))
