"""Largest box when the cap on Delta N_eff is replaced by the value where the isocurvature of the quanta costs 4 units of chi2 (b1). Edges of a4."""
from scipy.interpolate import CubicSpline
from a4_region import box, sys, json, math, np, HERE, save

rows = json.load(open(HERE / "b1_isocurvature.json")) + json.load(open(HERE / "b1_isocurvature_more.json"))
chi = {(r["dN"], r["isocurvature_sign"]): r["chi2"] for r in rows}
x = sorted({r["dN"] for r in rows if r["isocurvature_sign"] == 1})
rise = [chi[(d, 1)] - chi[(d, 0)] for d in x]
abs_rise = [chi[(d, 1)] - chi[(0.0, 0)] for d in x]
cap = float(np.exp(np.interp(math.log(4), np.log(rise), np.log(x))))
ed = json.load(open(HERE / "a4_region.json"))["edges"]
sp = lambda sel: CubicSpline(*np.log(np.array(sorted((r["at"], r["value"]) for r in ed if sel(r)))).T)  # noqa: E731
cmax, Eg = sp(lambda r: r["kind"] == "cmax"), sp(lambda r: r["kind"] == "Eg")
c076 = sp(lambda r: r["kind"] == "cmin" and r["cap"] == 0.076)
out = {"dNeff": x, "chi2_rise_at_fixed_dN": rise, "chi2_rise_from_LCDM": abs_rise, "cap_for_4_units": cap, "box": box(c076, cmax, Eg, 0.076 / cap),
       "note": "c_min moved by 0.076/cap: Delta N is inversely proportional to c_r (checked on the grid to 1e-3)"}
save("a8_isocurvature_box.json", out)
print(json.dumps(out, indent=1))
