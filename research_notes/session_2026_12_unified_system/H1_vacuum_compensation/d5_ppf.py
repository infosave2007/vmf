#!/usr/bin/env python3
"""D5: PPF against cuscuton perturbations, quadrupole, sigma8, at the r=1 minima; LCDM for reference."""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import h1lib as H

HERE = Path(__file__).resolve().parent


def init():
    global SZ
    SZ = H.setup()


def job(f):
    q = np.array([f[n] for n in H.mc.NAMES[:7]])
    m = H.mask(f["data"], SZ)
    out = {"model": f["model"], "delta0": f["delta0"], "data": f["data"]}
    for kind in (("cuscuton",) if f["model"] == "lcdm" else ("cuscuton", "ppf")):
        try:
            v, der, obs = H.exact(q, f["c_de"], f["r"], f["delta0"] or 1.0, lcdm=f["model"] == "lcdm", perturbations=kind, observables=True)
            out[kind] = {"chi2": float(v[m] @ v[m]), "sigma8": float(der[2]), "D_l_2_5": obs["D_l_TT"][2:6]}
        except Exception as e:
            out[kind] = {"error": str(e)[-160:]}
    return out


if __name__ == "__main__":
    fits = [f for f in json.loads((HERE / "fits.json").read_text())["fits"]
            if f["model"] == "lcdm" or f["model"] == "r1" and (f["delta0"] in (0.5, 1.0) or f["data"] in ("planck_desi", "planck_desi_dovekie"))]
    fits = [f for f in fits if f["model"] != "lcdm" or f["data"] in ("planck_desi", "planck_desi_dovekie")]
    with Pool(2, init) as pool:
        rows = pool.map(job, fits, chunksize=1)
    (HERE / "d5_ppf.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r)
