#!/usr/bin/env python3
"""Verifier: own beta-equilibrium tables (indep_t4.Model) -> repository joint test evaluate_table (unchanged).
Also the round-3 target a=-0.04 built in the verifier's own code (h(x) on g_omega) and the host, as pipeline checks."""
import json, math, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[3] / "verification"))
import indep_t4 as I
import nvg_heldout_joint_likelihood_audit as JL

C3 = I.C3


class Tgt(I.Model):
    def __init__(self, a):
        super().__init__("host"); self.a = a

    def eps_fixed(self, npn, nnn, Phi, y):
        n = npn + nnn
        x = n / (0.15301 * C3); u = max(x - 1, 0)
        h = 1 + self.a * u ** 3 * math.exp(-u / 0.6)
        e0 = super().eps_fixed(npn, nnn, Phi, y)
        gw = I.gTW("w", n)[0]
        return e0 + (h * h - 1) * gw * gw * n * n / (2 * I.TW["mw"] ** 2)


def run(m, label):
    n0 = 0.16 if m.mode == "R0" else __import__("scipy.optimize", fromlist=["brentq"]).brentq(lambda nf: I.Psnm(m, nf), 0.12, 0.19, xtol=1e-13)
    xs = np.unique(np.concatenate([np.logspace(-1, math.log10(12), int(round(250 * math.log10(120)))), [1.0, 2.0, 3.0]]))
    rows = [I.beta(m, x * n0) for x in xs]
    nf = xs * n0
    eps = np.array([r[0] for r in rows]); P = np.array([r[1] for r in rows])
    # thermodynamic consistency of the beta table: P vs n^2 d(eps/n)/dn (spline-free central differences)
    ln = np.log(nf); f = eps / nf
    d = np.gradient(f, ln) * nf  # d(eps/n)/d ln n * n -> n^2 d(eps/n)/dn = n * d(eps/n)/dlnn
    Pfd = nf * np.gradient(f, ln)
    mask = (xs > 0.5)
    thermo = float(np.max(np.abs(Pfd[mask] - P[mask]) / np.abs(P[mask])))
    S2 = I.esym(m, 0.10)
    EPNM = m.thermo(0, 0.10 * C3)[0] / (0.10 * C3) - (938.918 if m.mode == "R0" else 939.0)
    Sg, Vg = [], []
    for nn in JL.N_GRID:
        if nn <= 0:
            Sg.append(0.0); Vg.append(0.0); continue
        n = nn * C3
        e, mup, mun, Pp, Phi, y = m.thermo(0.5 * n, 0.5 * n)
        Mst = (939.0 * y - Phi) if m.mode == "R3" else (939.0 - Phi)
        Sg.append(Mst - 939.0)
        # V = mu - E_F*  (time-like vector self-energy incl. rearrangement)
        EF = math.hypot(I.kF(0.5 * n), Mst)
        Vg.append(mup - EF)
    res = JL.evaluate_table(nf, eps, P, S2_0p10=S2, EPNM_0p10=EPNM, fields=(JL.N_GRID, np.array(Sg), np.array(Vg)), n0_fm3=n0,
                            rotation=True, vacuum_applicable=False, label=label)
    lk = (res.get("likelihood") or {}).get("primary_rotation") or {}
    return {"status": res.get("status"), "n0": n0, "S2_0p10": S2, "EPNM_0p10": EPNM, "thermo_fd_max_rel_x>0.5": thermo,
            "chi2": lk.get("chi2"), "p": lk.get("p_chi2_nu"), "max_abs_z": lk.get("max_abs_z_PIT"), "z": lk.get("z_PIT"),
            "passes_S": lk.get("passes_S"), "M_max": (res.get("stars") or {}).get("M_max"),
            "split_16O": (res.get("spin_orbit") or {}).get("split_16O_1p_LDA_MeV"), "passes_O": (res.get("spin_orbit") or {}).get("passes_O")}


out = {}
for lab, m in (("host", I.Model("host")), ("TGT_a-0.04", Tgt(-0.04)), ("R2", I.Model("R2")), ("R3", I.Model("R3")), ("R0", I.Model("R0"))):
    t = time.time()
    try:
        out[lab] = run(m, lab)
    except Exception as exc:
        out[lab] = {"error": repr(exc)}
    out[lab]["wall"] = time.time() - t
    print(lab, json.dumps(out[lab], default=str), flush=True)
(HERE / "indep_joint_results.json").write_text(json.dumps(out, indent=1, default=str))
