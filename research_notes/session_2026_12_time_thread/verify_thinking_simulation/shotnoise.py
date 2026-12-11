import numpy as np, json, lindblad_reservoir as L
from sweeps_lite import score
L.WASH, L.NTR, L.NTE = 300, 3500, 1500
out = {}
for seed in (11, 12):
    bits, u, mask = L.inputs(seed)
    Fb, Fc = L.run(.5*bits, mask), L.run(u, mask)
    r = np.random.default_rng(seed)
    for N in (1, 10, 100, 1e3, 1e4, 1e5, 1e6):
        nz = lambda F: F + r.normal(size=F.shape) * np.sqrt(np.clip(F*(1-F), 1e-12, None)/N)
        bern = (r.binomial(int(N), np.clip(Fb,0,1)) / N) if N <= 1e4 else None
        d = {"xor_gauss": score(nz(Fb), L.targets(.5*bits, bits)["xor"], True),
             "narma2_gauss": score(nz(Fc), L.targets(u, bits)["narma2"])}
        if bern is not None: d["xor_binomial"] = score(bern, L.targets(.5*bits, bits)["xor"], True)
        out[f"seed{seed}_N={N:g}"] = d; print(seed, N, d, flush=True)
json.dump(out, open("shotnoise.json","w"), indent=1)
