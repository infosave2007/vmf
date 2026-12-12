# Ward identity of the repo one-loop kernel: (a) call the repo kernel with arbitrary M, nu (no model input), (b) own brute-force kernel by plain trapezoid on a big grid.
import sys, json, math, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/user/vmf/verification")
import nvg_thermal_master_response as tmr
out = {}
rows = []
for (M, nu, q, T, z) in [(600.0, 700.0, 100.0, 70.0, 70j), (300.0, 500.0, 250.0, 40.0, 30j), (939.0, 0.0, 100.0, 70.0, 70j), (450.0, 800.0, 100.0, 70.0, 5j)]:
    for po, uo in ((24, 24), (160, 120)):
        vv, vs, ss, vL, sL, LL = tmr.finite_temperature_master_kernel(M, nu, q, T, z, p_order=po, u_order=uo)
        w = max(abs(q*vL - z*vv)/max(abs(q*vL), abs(z*vv), 1.0), abs(q*sL - z*vs)/max(abs(q*sL), abs(z*vs), 1.0), abs(q*LL - z*vL)/max(abs(q*LL), abs(z*vL), 1.0))
        rows.append(dict(M=M, nu=nu, q=q, T=T, z=str(z), p_order=po, u_order=uo, ward=w, vv=[vv.real, vv.imag]))
        print(rows[-1])
out["repo_kernel_arbitrary_M_nu"] = rows
# own brute-force vv and vL (Simpson in p and u), same formula class: full projector sum, deg 4
def own(M, nu, q, T, z, Np=4001, Nu=801, cut=3000.0):
    from scipy.integrate import simpson
    p = np.linspace(1e-6, cut, Np)[:, None]; u = np.linspace(-1, 1, Nu)[None, :]
    ep = np.sqrt(M*M + p*p); ek = np.sqrt(M*M + p*p + q*q + 2*p*q*u)
    f = lambda x: 1/(np.exp(np.clip(x, -700, 700)) + 1)
    tot = np.zeros(2, complex)
    for s in (1, -1):
        for t in (1, -1):
            ratio = (s*f((ep - s*nu)/T) - t*f((ek - t*nu)/T)) / (t*ek - s*ep - z)
            vv = (1 + s*t*(p*p + p*q*u + M*M)/(ep*ek))/2
            vl = (s*p*u/ep + t*(p*u + q)/ek)/2
            for i, v in enumerate((vv, vl)):
                tot[i] += simpson(simpson(p*p*ratio*v, x=u[0], axis=1), x=p[:, 0])
    return 4/(4*math.pi**2)*tot
M, nu, q, T, z = 600.0, 700.0, 100.0, 70.0, 70j
o = own(M, nu, q, T, z); r = tmr.finite_temperature_master_kernel(M, nu, q, T, z)
out["own_bruteforce_vs_repo"] = dict(own_vv=[o[0].real, o[0].imag], repo_vv=[r[0].real, r[0].imag], own_vL=[o[1].real, o[1].imag], repo_vL=[r[3].real, r[3].imag],
     own_ward=abs(q*o[1] - z*o[0])/max(abs(q*o[1]), abs(z*o[0])), degeneracy_used_by_repo=tmr.DEGENERACY)
print(out["own_bruteforce_vs_repo"])
json.dump(out, open("v8_ward.json", "w"), indent=1)
