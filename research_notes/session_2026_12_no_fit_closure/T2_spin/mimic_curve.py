"""Informational no-fit prediction: maximal Kerr-equivalent continuum-fitting spin a_K,eq(M).

For each mass M, the KH black hole with a -> a_max(M) has the largest efficiency eta_max(M) and the
smallest r_ISCO,min(M). a_K,eq(M) is the Kerr spin with the same eta (and separately the same r_ISCO).
A black hole of mass M whose Kerr-CF spin exceeds a_K,eq(M) would falsify NVG Kerr-Hayward.
Writes mimic_curve.json.
"""
from __future__ import annotations

import json
import multiprocessing as mpp
from pathlib import Path

import mpmath as mp

from kh_isco import a_max, isco, kerr_bpt

HERE = Path(__file__).resolve().parent
G_KM = mp.mpf("1.476625038")
ELLS = {"ell_A_2.2017km": mp.mpf("2.2016728785467903"), "ell_B_1.128km": mp.mpf("1.128")}
MASSES = [1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 5.4, 6.0, 7.0, 8.0, 10.0, 12.4, 15.0, 21.2, 30.0, 50.0]


def kerr_inv(target, key):
    lo, hi = mp.mpf(-1) + mp.mpf("1e-12"), mp.mpf(1) - mp.mpf("1e-14")
    inc = key == "eta"
    for _ in range(80):
        mid = (lo + hi) / 2
        v = kerr_bpt(mid)[key]
        if (v < target) == inc:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def one(args):
    name, ell, M = args
    l2 = (ell / (G_KM * M)) ** 2
    try:
        am = a_max(l2)
    except RuntimeError:
        am = mp.mpf(0)
    if am <= 0:
        return {"ell": name, "M": M, "a_max": 0.0, "note": "no horizon for any a"}
    row = {"ell": name, "M": M, "ell_over_M": float(mp.sqrt(l2)), "a_max": float(am)}
    for tag, frac in (("extremal", 1 - mp.mpf("1e-10")), ("cap0.998", mp.mpf("0.998"))):
        r = isco(am * frac, l2)
        row[tag] = {"r_isco_min": float(r["r_isco"]), "eta_max": float(r["eta"]),
                    "r_plus": float(r["r_plus"]),
                    "a_Kerr_equiv_by_eta": float(kerr_inv(r["eta"], "eta")),
                    "a_Kerr_equiv_by_risco": float(kerr_inv(r["r_isco"], "r_isco"))}
    return row


def main():
    jobs = [(n, e, M) for n, e in ELLS.items() for M in MASSES]
    with mpp.Pool(4) as p:
        rows = p.map(one, jobs)
    (HERE / "mimic_curve.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        if "extremal" in r:
            x = r["extremal"]
            print(r["ell"], r["M"], round(r["a_max"], 5), round(x["r_isco_min"], 4), round(x["eta_max"], 4),
                  round(x["a_Kerr_equiv_by_eta"], 5), round(x["a_Kerr_equiv_by_risco"], 5),
                  "| cap0.998:", round(r["cap0.998"]["a_Kerr_equiv_by_eta"], 5))
        else:
            print(r)


if __name__ == "__main__":
    main()
