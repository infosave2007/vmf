"""T2 driver: spin test of NVG Kerr-Hayward against continuum-fitting observables.

Follows declared.json (read at start; not modified).  Writes results_t2.json.
"""
from __future__ import annotations

import json
import multiprocessing as mp_pool
import sys
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kh_isco import a_max, degenerate_point, isco, kerr_bpt  # noqa: E402

DECL = json.loads((HERE / "declared.json").read_text())
G_KM = mp.mpf(DECL["fixed_inputs"]["GM_sun_over_c2_km"])
ELLS = {"ell_A_2.2017km": mp.mpf(DECL["fixed_inputs"]["ell_km_values"]["ell_A"]),
        "ell_B_1.128km": mp.mpf(DECL["fixed_inputs"]["ell_km_values"]["ell_B"])}
EPS_EXT = mp.mpf("1e-10")
N_MASS = 41
THORNE_LIKE = mp.mpf("0.998")


def f(x, n=8):
    return float(mp.nstr(x, n)) if not isinstance(x, (bool, str, type(None))) else x


def l2_of(ell_km, M):
    return (ell_km / (G_KM * mp.mpf(M))) ** 2


def kh_reach(l2, cap=1):
    am = a_max(l2)
    a_top = am * (1 - EPS_EXT) * cap
    pro = isco(a_top, l2)
    ret = isco(-a_top, l2)
    return {"a_max": am, "a_top": a_top,
            "r_min": pro["r_isco"], "r_max": ret["r_isco"],
            "eta_max": pro["eta"], "eta_min": ret["eta"],
            "r_plus_at_top": pro["r_plus"]}


def overlap(lo1, hi1, lo2, hi2):
    return max(lo1, lo2) <= min(hi1, hi2)


def solve_a(target, key, l2, a_top, increasing):
    """Find a in [-a_top, a_top] with isco(a)[key] == target (bisection). None if out of range."""
    lo, hi = -a_top, a_top
    vlo, vhi = isco(lo, l2)[key], isco(hi, l2)[key]
    if not (min(vlo, vhi) <= target <= max(vlo, vhi)):
        return None
    for _ in range(36):
        mid = (lo + hi) / 2
        v = isco(mid, l2)[key]
        if (v < target) == increasing:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def validation():
    out = {"kerr": [], "a_max_review": []}
    ok = True
    for a in ["-0.9", "0", "0.5", "0.9", "0.99", "0.998", "0.9999"]:
        n, k = isco(a, 0), kerr_bpt(a)
        er = abs(n["r_isco"] - k["r_isco"]) / k["r_isco"]
        ee = abs(n["E_isco"] - k["E_isco"]) / k["E_isco"]
        ok &= bool(er < 1e-8 and ee < 1e-8)
        out["kerr"].append({"a": float(a), "r_isco_num": f(n["r_isco"], 12), "r_isco_BPT": f(k["r_isco"], 12),
                            "rel_err_r": float(er), "rel_err_E": float(ee)})
    for M, ref in [(5.4, 0.876), (12.4, 0.973), (21.2, 0.990)]:
        am = a_max(l2_of(ELLS["ell_A_2.2017km"], M))
        ok &= bool(abs(am - ref) <= 0.001)
        out["a_max_review"].append({"M": M, "a_max": f(am), "review": ref})
    # ell -> 0 continuity: tiny ell must approach Kerr
    n = isco("0.9", mp.mpf("1e-12"))
    out["tiny_ell_check_rel_diff_a0.9"] = float(abs(n["r_isco"] - kerr_bpt("0.9")["r_isco"]) / kerr_bpt("0.9")["r_isco"])
    out["passed"] = bool(ok)
    return out


def monotonic_check(l2):
    am = a_max(l2) * (1 - EPS_EXT)
    avals = [-am + 2 * am * k / 20 for k in range(21)]
    rs = [isco(a, l2) for a in avals]
    r_dec = all(rs[i + 1]["r_isco"] < rs[i]["r_isco"] for i in range(20))
    e_inc = all(rs[i + 1]["eta"] > rs[i]["eta"] for i in range(20))
    return bool(r_dec and e_inc)


def mass_options(obj):
    opts = [("primary", obj["M"], obj["M_ref"])]
    if "M_alt" in obj:
        opts.append(("alt", obj["M_alt"], obj["M_alt_ref"]))
    return opts


def analyse_object(obj, ell_name, ell_km):
    a_lo, a_hi = obj["a_lo"], obj["a_hi"]
    k_lo, k_hi = kerr_bpt(a_lo), kerr_bpt(a_hi)
    R_obs = (k_hi["r_isco"], k_lo["r_isco"])
    Eta_obs = (k_lo["eta"], k_hi["eta"])
    res = {"name": obj["name"], "confidence": obj["confidence"], "a_interval_kerr": [a_lo, a_hi],
           "R_obs": [f(R_obs[0]), f(R_obs[1])], "Eta_obs": [f(Eta_obs[0]), f(Eta_obs[1])], "mass_options": []}
    all_pass = True
    for label, (Mc, Mm, Mp), ref in mass_options(obj):
        grid = [mp.mpf(Mc - Mm) + (mp.mpf(Mm + Mp)) * k / (N_MASS - 1) for k in range(N_MASS)]
        pr_any = pe_any = False
        pr_any_cap = pe_any_cap = False
        rows = []
        for M in grid:
            l2 = l2_of(ell_km, M)
            kr = kh_reach(l2)
            pr = overlap(kr["r_min"], kr["r_max"], *R_obs)
            pe = overlap(kr["eta_min"], kr["eta_max"], *Eta_obs)
            pr_any |= pr
            pe_any |= pe
            rows.append((M, kr, pr, pe))
        # endpoints + central detail; Thorne-like cap on min/central/max masses
        detail = []
        for M in (grid[0], mp.mpf(Mc), grid[-1]):
            l2 = l2_of(ell_km, M)
            kr = kh_reach(l2)
            kc = kh_reach(l2, cap=THORNE_LIKE)
            prc = overlap(kc["r_min"], kc["r_max"], *R_obs)
            pec = overlap(kc["eta_min"], kc["eta_max"], *Eta_obs)
            pr_any_cap |= prc
            pe_any_cap |= pec
            # spin needed in KH to reach the Kerr-allowed bound closest to KH reach (least extreme spin)
            a_req_r = solve_a(R_obs[1], "r_isco", l2, kr["a_top"], increasing=False)
            a_req_e = solve_a(Eta_obs[0], "eta", l2, kr["a_top"], increasing=True)
            a_hi_r = solve_a(R_obs[0], "r_isco", l2, kr["a_top"], increasing=False) if a_hi < 1 else None
            detail.append({
                "M_msun": f(M, 6), "ell_over_M": f(mp.sqrt(l2)), "a_max": f(kr["a_max"]),
                "r_degenerate_horizon": f(degenerate_point(l2)[0]),
                "KH_r_isco_range_[a_max,-a_max]": [f(kr["r_min"]), f(kr["r_max"])],
                "KH_eta_range": [f(kr["eta_min"]), f(kr["eta_max"])],
                "Thorne_like_cap_0.998a_max": {"r_min": f(kc["r_min"]), "eta_max": f(kc["eta_max"]),
                                               "pass_r": prc, "pass_eta": pec},
                "a_req_KH_for_Kerr_r_bound_at_a_lo": f(a_req_r) if a_req_r is not None else None,
                "a_req_over_a_max_r": f(a_req_r / kr["a_max"]) if a_req_r is not None else None,
                "one_minus_areq_over_amax_r": f(1 - a_req_r / kr["a_max"], 4) if a_req_r is not None else None,
                "a_req_KH_for_Kerr_eta_bound_at_a_lo": f(a_req_e) if a_req_e is not None else None,
                "one_minus_areq_over_amax_eta": f(1 - a_req_e / kr["a_max"], 4) if a_req_e is not None else None,
                "a_KH_for_Kerr_r_at_a_hi": f(a_hi_r) if a_hi_r is not None else None,
            })
        p = bool(pr_any and pe_any)
        all_pass &= p
        worst = rows[0][1]
        res["mass_options"].append({
            "label": label, "M": [Mc, Mm, Mp], "M_ref": ref,
            "pass_risco_any_M": bool(pr_any), "pass_eta_any_M": bool(pe_any), "PASS": p,
            "pass_at_lowest_mass": bool(rows[0][2] and rows[0][3]),
            "n_mass_points_passing": int(sum(1 for r in rows if r[2] and r[3])),
            "lowest_mass_KH_r_min": f(worst["r_min"]), "lowest_mass_KH_eta_max": f(worst["eta_max"]),
            "info_Thorne_like_cap_pass_any_of_3_masses": bool(pr_any_cap and pe_any_cap),
            "detail_min_central_max_mass": detail,
        })
    res["PASS"] = bool(all_pass)
    return res


def repo_crosscheck():
    try:
        sys.path.insert(0, str(HERE.parents[2] / "verification"))
        import nvg_frontier112_microquasar_hfqpo_isco_eht_kerr_hayward_audit as fr  # read-only import
        lo = float(ELLS["ell_A_2.2017km"] / (G_KM * 12.4))
        theirs = fr._find_isco_and_32qpo(12.4, 0.9, lo)["r_ISCO_M"]
        mine = isco("0.9", mp.mpf(lo) ** 2)["r_isco"]
        return {"case": "M=12.4, a=0.9, ell_A", "repo_r_isco": theirs, "own_r_isco": f(mine, 10),
                "rel_diff": float(abs(mine - theirs) / mine)}
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)}


def main():
    val = validation()
    print("validation", val["passed"], flush=True)
    out = {"schema": "T2_spin.results.v1", "declared_file": "declared.json", "validation": val,
           "repo_crosscheck": repo_crosscheck(), "ell": {}}
    for ell_name, ell_km in ELLS.items():
        mono = monotonic_check(l2_of(ell_km, 5.4))
        with mp_pool.Pool(4) as pool:
            objs = pool.starmap(analyse_object, [(obj, ell_name, ell_km) for obj in DECL["objects"]])
        for r in objs:
            print(ell_name, r["name"], r["PASS"], flush=True)
        n_fail = sum(1 for r in objs if not r["PASS"])
        out["ell"][ell_name] = {
            "ell_km": f(ell_km, 12), "monotonic_in_a_checked_at_5.4Msun": mono,
            "objects": objs, "n_pass": len(objs) - n_fail, "n_fail": n_fail,
            "tension_survives": bool(n_fail > 0),
        }
    out["validation_gate_passed"] = val["passed"]
    (HERE / "results_t2.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {"n_pass": v["n_pass"], "tension_survives": v["tension_survives"]} for k, v in out["ell"].items()}))


if __name__ == "__main__":
    main()
