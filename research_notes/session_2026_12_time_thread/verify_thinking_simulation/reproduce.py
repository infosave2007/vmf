import numpy as np, sys, json
sys.path.insert(0, '.')
import lindblad_reservoir as L
out = {}
# author's input stream regenerated from the same seed/sequence (data only, no author code)
r = np.random.default_rng(20261211); n = 200+3000+1000+1500
bits = r.integers(0, 2, n); uc = r.uniform(0, .5, n)
mask = r.choice([-1., 1.], 30) * r.uniform(.5, 1., 30)
L.WASH, L.NTR, L.NTE = 200, 4000, 1500
for lab, g in (('open', 1.0), ('closed', 0.0)):
    Fc = L.run(uc, mask, gam=g); Fb = L.run(.5*bits, mask, gam=g)
    out[lab+'_authorinputs'] = L.evaluate(Fc, Fb, uc, bits)
    print(lab, out[lab+'_authorinputs'], flush=True)
# fresh seeds
L.WASH, L.NTR, L.NTE = 300, 3500, 1500
for seed in (1, 2, 3, 4, 5):
    b, u, m = L.inputs(seed)
    for lab, g in (('open', 1.0), ('closed', 0.0)):
        res = L.evaluate(L.run(u, m, gam=g), L.run(.5*b, m, gam=g), u, b)
        out[f'{lab}_seed{seed}'] = res; print(lab, seed, res, flush=True)
json.dump(out, open('reproduce.json', 'w'), indent=1)
