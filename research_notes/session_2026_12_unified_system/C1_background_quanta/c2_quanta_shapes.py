"""Charge q=a^4 rho/hbar of chi quanta against C for every shape of F (delta=0.0104), track P=43.6; checks at P=40 and 50 for two shapes."""
from cbg import *
from multiprocessing import Pool
CG = [1., 10., 60., 125., 249., 500., 1000., 3000., 7000., 20000.]
def job(a):
    lab, P = a; U, I, o, tr = reference_track(P, **SHAPES[lab]); n = numbers(U, tr, KS, [(.0104, c) for c in CG]); q = []; e = []
    for z in n:
        x, d = charge(z); q.append(x); lo = d[0]/d.max(); hi = d[-1]/d.max(); e.append([float(lo), float(hi), float(KS[d.argmax()]), charge(z[KS < 8], KS[KS < 8])[0]])
    nn = numbers(U, tr, KS, [(.0104, 249.)], res=.02, D=300.)[0]
    return lab, P, dict(q=q, edge_low_high_kpeak_qbelow8=e, q249_fine=charge(nn)[0], log10n_C249=[round(float(math.log10(max(z, 1e-30))), 4) for z in n[4]])
if __name__ == "__main__":
    out = {"C": CG, "log10k": np.log10(KS).round(3).tolist(), "shapes": {}}
    with Pool(2) as p:
        for lab, P, r in p.imap(job, [(l, 43.6) for l in SHAPES]+[(l, P) for P in (40., 50.) for l in (MAIN, "edge 2, quintic 8")]):
            out["shapes"][lab+("" if P == 43.6 else f" | P={P}")] = r; print("%-50s P=%g"%(lab, P), " ".join("%.4g" % x for x in r["q"]), "| C=249: lo %.1e hi %.1e kpk %.2f q<8 %.4g fine %.5g" % (*r["edge_low_high_kpeak_qbelow8"][4], r["q249_fine"]), flush=True)
    json.dump(out, open(HERE/"c2_quanta_shapes.json", "w"), indent=0)
