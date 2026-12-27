"""V1 for ten fits: scatter of chi_0 at mu=0, 0.3, 1 H_0 against the stored numbers of the builder. argv: points"""
from v1_modes import *
from multiprocessing import Pool
MU = (0., .3, 1.)
import v1_modes; v1_modes.PH = (.98, 1.02)
def one(a):
    d = make(*a); S = Modes(d); return dict(m=a[0], alpha=a[1], fit=a[2], P=d["r"]["P"], r_shift=d["r"]["r_shift"], fNL=d["r"]["fNL"], S=d["r"]["S_over_zeta"], T_dec=d["r"]["T_dec_GeV"], dN=d["dN"], cycles=sum(x != "trap" for x in d["chain"]), dphase=float(max(abs(d["chain"][i][0]-d["chain"][i-1][0]) for i in range(1, 5))) if "trap" not in d["chain"] else None, mu=MU, scatter=[S.scatter(x) for x in MU])
if __name__ == "__main__":
    B = {(r["m"], r["alpha"], r["fit"]): r for r in json.load(open(os.path.join(ROOT, "D4_joint_derived", "e1_corners.json")))}; fn = os.path.join(HERE, "v1_scatter.json"); out = json.load(open(fn)) if os.path.exists(fn) else []; F = sorted(json.load(open(os.path.join(ROOT, "D4_joint_derived", "b2_penalty.json")))["fsky1"]); F = F if len(sys.argv) < 3 else sys.argv[2].split(",")
    J = [(*map(float, x.split(":")), f) for x in sys.argv[1].split(",") for f in F]; J = [j for j in J if not any((r["m"], r["alpha"], r["fit"]) == j for r in out)]
    with Pool(int(os.environ.get("NP", "2"))) as p:
        for r in p.imap(one, J):
            b = B.get((r["m"], r["alpha"], r["fit"])); r["builder"] = b and [b["scatter"][list(b["mu"]).index(x)] for x in MU]; out.append(r); json.dump(out, open(fn, "w"), indent=0, default=float); print("%.3g %.2g %s" % (r["m"], r["alpha"], r["fit"]), [round(x, 4) for x in r["scatter"]], b and [round(x, 4) for x in r["builder"]], flush=True)
