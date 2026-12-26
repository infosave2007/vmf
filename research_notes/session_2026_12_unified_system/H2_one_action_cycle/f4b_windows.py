#!/usr/bin/env python3
"""F4b: variant B (axion-like W): how far below the top chi_0 may sit so that the shift of phi stays below the F5 limit."""
import math

from common import MAIN, build, deltaN, save  # noqa: F401


def one(f, th):
    kw = {"m": 3.6e-12 / f} if f >= 0.5 else {}
    M, info = build("pd_dovekie_d1", "B", chi0=f * th, f=f, **kw)
    d = deltaN(M, info, ("radiation",), min(0.04, 0.1 * (math.pi - th) / th))
    return {"f": f, "theta0": th, "chi0": f * th, "m": M.p.m, "r": d["dphi_freeze_dzeta"] / (-2 * math.sqrt(6)),
            "N1": d["radiation"]["N1"], "fNL": d["radiation"]["fNL"], "dphi_freeze_dzeta": d["dphi_freeze_dzeta"]}


def main():
    out = []
    for f in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.32):
        for th in (1.0, 1.5, 2.0, 2.2, 2.4, 2.6, 2.8, 2.9, 3.0, 3.05, 3.1):
            try:
                r = one(f, th)
            except (AssertionError, ArithmeticError, ValueError) as e:
                r = {"f": f, "theta0": th, "failed": str(e)}
            out.append(r)
            print(r, flush=True)
    save("f4b_windows.json", out)


if __name__ == "__main__":
    main()
