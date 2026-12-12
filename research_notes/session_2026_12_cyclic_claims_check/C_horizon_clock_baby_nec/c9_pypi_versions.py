#!/usr/bin/env python3
"""C9: PyPI versions of the two packages and a READ-ONLY text check of qdeco-bench 0.3.2.

Nothing downloaded is imported or executed. The sdist is treated as text.
Contact fields of the PyPI metadata are deliberately not copied into the result.
Run with:  python3 -I c9_pypi_versions.py
"""
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
META = HERE / "pypi_meta"
LIT = HERE / "lit"

out = {"packages": {}}
for pkg in ("qdeco-bench", "regbh-bench"):
    d = json.loads((META / f"{pkg}.json").read_text(encoding="utf-8"))
    rel = {}
    for ver, files in sorted(d["releases"].items()):
        rel[ver] = [{"filename": f["filename"], "type": f["packagetype"], "upload_time_utc": f["upload_time_iso_8601"],
                     "size": f["size"], "yanked": f.get("yanked"), "sha256": f["digests"]["sha256"]} for f in files]
    out["packages"][pkg] = {"latest": d["info"]["version"], "requires_python": d["info"].get("requires_python"),
                            "versions": sorted(rel), "files": rel}

out["claimed"] = {"qdeco-bench": "0.3.2", "regbh-bench": "0.2.0"}
out["exists"] = {p: out["claimed"][p] in out["packages"][p]["versions"] for p in out["claimed"]}
out["qdeco_0.3.1_on_pypi"] = "0.3.1" in out["packages"]["qdeco-bench"]["versions"]

# integrity of the downloaded sdists against the PyPI digests
dl = {"qdeco-bench": LIT / "sdist_qdeco_032/qdeco_bench-0.3.2.tar.gz", "regbh-bench": LIT / "sdist_regbh_020/regbh_bench-0.2.0.tar.gz"}
out["sdist_sha256_match"] = {}
for pkg, path in dl.items():
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    want = [f["sha256"] for f in out["packages"][pkg]["files"][out["claimed"][pkg]] if f["type"] == "sdist"][0]
    out["sdist_sha256_match"][pkg] = (h == want)

# text check of the two earlier defects (as data)
src = (LIT / "sdist_qdeco_032/qdeco_bench-0.3.2/src/qdeco_bench/decoherence.py").read_text(encoding="utf-8")
lines = src.splitlines()


def find(pattern):
    return [{"line": i, "text": l.strip()} for i, l in enumerate(lines, 1) if re.search(pattern, l)]


start = next(i for i, l in enumerate(lines) if l.startswith("def magnetic_johnson_noise_hz"))
end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("def ") or lines[i].startswith("@"))
body = "\n".join(l for l in lines[start:end] if not l.strip().startswith("#"))
code_only = body.split('"""')[2] if body.count('"""') >= 2 else body   # function body without the docstring

out["defect_1_johnson_coefficient"] = {
    "earlier_finding": "v0.3.1 used 3/(16 pi); independent derivation: 1/(64 pi) for dBz/dx, 1/(32 pi) for dBz/dz",
    "v0.3.2_code_lines": find(r"coeff = "),
    "old_coefficient_3/(16 pi)_still_in_function_code": bool(re.search(r"3(\.0)?\s*/\s*\(\s*16(\.0)?\s*\*\s*math\.pi", code_only)),
    "has_1/(64 pi)": bool(re.search(r"1\.0\s*/\s*\(64\.0\s*\*\s*math\.pi\)", code_only)),
    "has_1/(32 pi)": bool(re.search(r"1\.0\s*/\s*\(32\.0\s*\*\s*math\.pi\)", code_only)),
    "rate_line": find(r"return float\(0\.5 \* \(\(mu_moment"),
}
out["defect_1_johnson_coefficient"]["fixed_by_reading"] = (
    out["defect_1_johnson_coefficient"]["has_1/(64 pi)"] and out["defect_1_johnson_coefficient"]["has_1/(32 pi)"]
    and not out["defect_1_johnson_coefficient"]["old_coefficient_3/(16 pi)_still_in_function_code"])

chi = -1.0
chi_eff = chi / (1.0 + chi / 3.0)
out["defect_2_demagnetising_factor"] = {
    "earlier_finding": "no demagnetising factor; for chi = -1 the rate was low by 2.25",
    "v0.3.2_code_lines": find(r"chi_eff"),
    "has_chi_eff_formula": bool(re.search(r"chi_eff = chi_mag / \(1\.0 \+ chi_mag / 3\.0\)", code_only)),
    "moment_uses_chi_eff": bool(re.search(r"mu_moment = abs\(chi_eff\)", code_only)),
    "my_arithmetic_chi_eff_for_chi=-1": chi_eff,
    "my_arithmetic_rate_factor": chi_eff**2,
}
out["defect_2_demagnetising_factor"]["fixed_by_reading"] = (
    out["defect_2_demagnetising_factor"]["has_chi_eff_formula"] and out["defect_2_demagnetising_factor"]["moment_uses_chi_eff"]
    and abs(chi_eff**2 - 2.25) < 1e-12)

sd = LIT / "sdist_qdeco_032/qdeco_bench-0.3.2"
out["sdist_contents_note"] = {
    "top_level": sorted(p.name for p in sd.iterdir()),
    "docs_MODELS_md_in_sdist": (sd / "docs/MODELS.md").exists(),
    "CHANGELOG_in_sdist": any(p.name.upper().startswith("CHANGELOG") for p in sd.iterdir()),
}
out["not_done"] = "tests of 0.3.2 were NOT run (downloaded code is not executed); other earlier defects (CSL quadrature, optical orientation factor, doc labels) not rechecked"

(HERE / "c9_pypi_versions.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
slim = {k: v for k, v in out.items() if k != "packages"}
print(json.dumps(slim, indent=2))
for p, v in out["packages"].items():
    print(p, v["versions"], [(f["filename"], f["upload_time_utc"][:19]) for fs in v["files"].values() for f in fs])
