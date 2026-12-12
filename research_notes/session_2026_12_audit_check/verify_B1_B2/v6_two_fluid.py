import json, math, sys, numpy as np
from scipy.optimize import brentq, root
from scipy.interpolate import CubicSpline
from v_tov import TabEOS, DarkEOS, star, HC
T = np.loadtxt("v3_vis_eos.txt")
vis = TabEOS(T[:,0], T[:,1], kind="cubic")
lnmu = CubicSpline(np.log(T[:,0]), np.log((T[:,1]+T[:,0])/T[:,3]))   # mu_B = (eps+P)/n_b
out = {}

def solve_star(dark, Mt, f, guess=None, rtol=1e-9):
    """find central pressures giving total mass Mt and dark mass fraction f"""
    if f == 0.0:
        lp = brentq(lambda lp: star([vis],[math.exp(lp)], rtol=rtol)["M"]-Mt, math.log(5), math.log(400), xtol=1e-11)
        s = star([vis],[math.exp(lp)], rtol=rtol); s["u"] = [lp, None]; return s
    def fr(lpv, lpd):
        s = star([vis, dark],[math.exp(lpv), math.exp(lpd)], rtol=rtol)
        return s
    if guess is None or guess[1] is None:
        lpv0 = guess[0] if guess else math.log(60.0)
        lpd0 = brentq(lambda lpd: math.log(fr(lpv0, lpd)["masses"][1]/fr(lpv0, lpd)["M"]/f), math.log(1e-4), math.log(20.0), xtol=1e-3)
        guess = [lpv0, lpd0]
    def res(u):
        s = fr(u[0], u[1])
        return [s["M"]-Mt, math.log(s["masses"][1]/s["M"]/f)]
    sol = root(res, guess, method="hybr", tol=1e-9)
    s = fr(sol.x[0], sol.x[1])
    s["u"] = [float(sol.x[0]), float(sol.x[1])]; s["ok"] = bool(abs(s["M"]-Mt)<1e-6 and abs(s["masses"][1]/s["M"]-f)<1e-6*max(f,1e-3)+1e-9)
    return s

def lam_of_f(dark, f, Mt=1.36, guess=None):
    s = solve_star(dark, Mt, f, guess)
    return s

if __name__ == "__main__":
    GD = float(sys.argv[1]) if len(sys.argv)>1 else 3000.0
    flist = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv)>2 else [0.0, 0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.10]
    dark = DarkEOS(GD)
    rows = []; g=None; U={}
    for f in flist:
        s = lam_of_f(dark, f, guess=g)
        g = s["u"]; U[f]=g
        row = dict(f=f, Lambda=s["Lambda"], R_out=s["R_out"], R_vis=s["radii"][0], R_dark=(s["radii"][1] if f>0 else 0.0), C=s["C"], k2=s["k2"], yR=s["yR"], ok=s.get("ok",True))
        rows.append(row); print(json.dumps(row), flush=True)
        out["GD"]=GD; out["lambda_1p36"]=rows
        json.dump(out, open("v6_two_fluid_GD%d.json"%int(GD),"w"), indent=1)
    if 0.05 in U and 0.07 in U:
        def cross(target, a, b):
            return brentq(lambda f: lam_of_f(dark, f, guess=U[0.05])["Lambda"]-target, a, b, xtol=2e-6)
        out["f_at_720"] = cross(720.0, 0.05, 0.07)
        L = {r["f"]: r["Lambda"] for r in rows}
        out["f_at_720_linear_between_5_and_7pct"] = 0.05 + 0.02*(720-L[0.05])/(L[0.07]-L[0.05])
        print("crossing720", out["f_at_720"], "linear rule", out["f_at_720_linear_between_5_and_7pct"], flush=True)
        s5 = lam_of_f(dark, 0.05, guess=U[0.05])
        s5x = star([vis,dark],[math.exp(s5["u"][0]), math.exp(s5["u"][1])], match_extra_km=20.0, rtol=1e-9)
        out["vacuum_extension_f5"] = dict(Lambda=s5["Lambda"], Lambda_matched_20km_further=s5x["Lambda"])
        print(out["vacuum_extension_f5"], flush=True)
    # chemical equilibrium mu_chi = mu_B at the centre: f_DM is then fixed
    def eq_star(lpv):
        pv = math.exp(lpv); muB = math.exp(float(lnmu(lpv)))
        pd = dark.P_of_mu(muB)
        if pd <= 1e-9: return star([vis],[pv], rtol=1e-9), 0.0
        return star([vis,dark],[pv,pd], rtol=1e-9), pd
    lp = brentq(lambda lp: eq_star(lp)[0]["M"]-1.36, math.log(20), math.log(400), xtol=1e-8)
    s, pd = eq_star(lp)
    out["chem_equilibrium_1p36"] = dict(f_DM=s["masses"][1]/s["M"], R_vis=s["radii"][0], R_dark=s["radii"][1], Lambda=s["Lambda"], muB_centre=math.exp(float(lnmu(lp))), P_dark_c=pd, P_vis_c=math.exp(lp))
    print(out["chem_equilibrium_1p36"], flush=True)
    json.dump(out, open("v6_two_fluid_GD%d.json"%int(GD),"w"), indent=1)
