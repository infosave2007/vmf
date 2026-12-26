"""Second background solver (h2core of the builder, other clocks and matching) at joint points of variant C with slow decay."""
from cfit import *
sys.path.insert(0, str(HERE.parent/"H2_one_action_cycle"))
import h2core as h2
if __name__ == "__main__":
    M = json.load(open(HERE/"c6_map.json")); out = {}; st = FITS["pd_dovekie_d1"]
    for k in ("1e-15:1e-18", "1e-13:1e-20", "1e-12:1e-22", "1e-11:1e-20"):
        r = M[k]; U, I, o, _ = solve(st, r["m"], r["alpha"], SHAPES[MAIN], R0=r["R0_over_hbar"]*HB(2.2e16), C=r["C"], P=r["P"], tune_only=True, n_outer=3); b = U.__dict__; H = slices(I)
        def cyc2(chi, stop=None): return h2.Model(h2.Params(P=U.P, V_DE=U.VDE, c_de=U.cde, x_s=U.xs, delta0=U.d0, chi0=.5, m=U.m, alpha=U.al, B=U.B, C=U.C, R0=U.R0, n_sw=200.)).cycle(I["phase"], chi, stop_H=stop)
        q = cyc2(.5); row = {"phi_freeze": [float(o["phi_freeze"]), float(q["phi_freeze"])], "N_end": [float(o["n_end"]), float(q["N_end"])], "lnR": [math.log(o["R"]), math.log(q["R"])], "lnM": [math.log(o["M"]), math.log(q["M"])], "phase_end": [float(o["phi_end"]), float(q["phase_end"])]}
        a, c = cyc2(.51, H["radiation"]), cyc2(.49, H["radiation"]); a2, c2 = U.cyc(I["phase"], .51, stopH=H["radiation"]), U.cyc(I["phase"], .49, stopH=H["radiation"])
        row["N1"] = [(a2["N"]-c2["N"])/.02, float(a["N_stop"]-c["N_stop"])/.02] ; a, c = cyc2(.51), cyc2(.49); row["r_shift"] = [r["r_shift"], float(-(a["phi_freeze"]-c["phi_freeze"])/.02/row["N1"][1]/2/math.sqrt(6))]
        out[k] = row; print(k, row, flush=True); json.dump(out, open(HERE/"c10_cross.json", "w"), indent=1, default=float)
