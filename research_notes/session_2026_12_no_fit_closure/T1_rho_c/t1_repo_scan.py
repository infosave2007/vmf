#!/usr/bin/env python3
"""T1 / M6: scan the repository for every place that sets the core density rho_c, ell or M_crit.

Read-only. Writes repo_scan.json. Classes:
  A  = U_W(0) = lambda W0^4/4  (1.429e11 MeV^4, 1.86e4 MeV/fm^3, ell 2.2017 km, M_crit 1.937, M_baby 0.7455)
  B  = W0^4 = M_Omega^4         (5.44e11 MeV^4, 7.09e4 MeV/fm^3, 1.26e17 g/cm^3, ell 1.128 km, M_crit 0.99)
  K  = kappa_g scan of both A and B
  MS = Migdal-Shifman U_MS(0) = lambda W0^4/8 (7.146e10, ell 3.114 km, M_crit 2.739)
  D  = article rho_c,density = 0.375 MeV/fm^3 (old phase-chemical-potential branch)
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/user/vmf")
OUT = Path(__file__).resolve().parent / "repo_scan.json"
SKIP_DIRS = {".git", ".venv-research", ".venv", "node_modules", "__pycache__"}
SKIP_PREFIX = ("research_notes/session_2026_12_no_fit_closure",)
EXT = {".py", ".md", ".tex", ".json", ".html"}

PATTERNS = {
    "A": [
        r"2\.201[67]\d*\s*(km)?", r"1\.429\d*e\+?11", r"1\.43e11", r"1\.86\d*e\+?4\s*MeV",
        r"1\.93[67]\d*", r"0\.7455", r"LAM_W\s*/\s*4(\.0)?\)\s*\*\s*\(?\w*W0", r"0\.25\s*\*\s*(lam|LAM)\w*\s*\*\s*\(?W0",
        r"\b(lam|LAM|LAMBDA|lam_W|lambda_W)\w*\s*\*\s*\(?W0\w*\s*\*\*\s*4\)?\s*/\s*4", r"1\.05\s*\*\s*859(\.0)?\s*\*\*\s*4\s*/\s*4",
        r"\(lam\s*/\s*4\)\s*\*\s*\(W0\*\*4\)", r"U_W\(0\)", r"ρ_c\s*=\s*U_W\(0\)",
        r"\\lambda_?\{?W?\}?\s*W_?0?\^4\s*/\s*4", r"λ\s*W0⁴\s*/\s*4",
    ],
    "B": [
        r"M_Omega_0\s*\*\*\s*4", r"M_omega_0\)\s*\*\*\s*4", r"m_omega\s*\*\*\s*4\s*/\s*HBAR", r"W_vac_MeV\s*\*\*\s*4\s*/",
        r"7\.0[89]\s*(e\+?4|\s*\\times\s*10\^\{?4|\s*×\s*10)", r"(?<![\d.])1\.128(0\d*)?(e3)?(?![\d])(?!\d*e-)", r"1\.26\s*(\\times|×|x|e)\s*\{?10\^?\{?17|1\.26e17",
        r"kappa_g\s*=\s*4(\.0)?\s*/", r"M_\{\\Omega,0\}\^4", r"M_\\Omega\^4", r"rho_c\s*=\s*W0\^4", r"W_0\^4/\(\\hbar c\)\^3",
        r"(?<![\d.])0\.99\d?\s*M(_\\odot|☉|_sun|sun| ?M)", r"(?<![\d.])0\.9923[3-6]\d*",
    ],
    "K": [r"kappa_g", r"κ_g", r"\\kappa_g"],
    "MS": [r"7\.146e10", r"(?<![\d.])3\.11(36\d*|4)(?![\d])(?!\d*e-)", r"(?<![\d.])2\.739(1\d*)?(?![\d])(?!\d*e-)", r"U_MS"],
    "D": [r"0\.375\s*(\\text\{\s*)?MeV/fm"],
}
COMPILED = {k: [re.compile(p) for p in v] for k, v in PATTERNS.items()}
# relevance filter: a file must mention a core/ell/density concept, to avoid unrelated numeric hits
RELEVANT = re.compile(r"rho_c|ρ_c|\\rho_c|rho_\{?c|ell_NVG|ELL_NVG|l_NVG|ℓ|M_crit|M_CRIT|Hayward|eps_max|kappa_g|U_W\(0\)|bounce|de Sitter|r_c\b|RHO_C", re.I)


def area(rel: str) -> str:
    if rel.startswith("verification/"):
        return "verification"
    for a in ("preprints/", "article/", "docs/", "papers/", "research_notes/", "scratch/", "visualization/", "reports/"):
        if rel.startswith(a):
            return a.rstrip("/")
    return "root"


def scan() -> dict:
    files = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.suffix not in EXT:
            continue
        rel = p.relative_to(ROOT).as_posix()
        if any(part in SKIP_DIRS for part in p.parts) or rel.startswith(SKIP_PREFIX):
            continue
        try:
            text = p.read_text(errors="ignore")
        except Exception:
            continue
        if p.suffix == ".json" and len(text) > 3_000_000:
            continue
        if not RELEVANT.search(text):
            continue
        hits = defaultdict(list)
        for ln, line in enumerate(text.splitlines(), 1):
            if len(line) > 600:
                line = line[:600]
            for cls, pats in COMPILED.items():
                for pat in pats:
                    m = pat.search(line)
                    if m:
                        hits[cls].append({"line": ln, "match": m.group(0).strip()})
                        break
        # drop weak single-hit classes that are pure numeric coincidences in JSON
        if not hits:
            continue
        if p.suffix == ".json" and not re.search(r"rho_c|ell|M_crit|kappa", text):
            continue
        classes = sorted(hits)
        files.append({
            "path": rel, "area": area(rel), "classes": classes,
            "counts": {k: len(v) for k, v in hits.items()},
            "examples": {k: sorted({h["match"] for h in v})[:6] for k, v in hits.items()},
            "first_lines": {k: [h["line"] for h in v[:5]] for k, v in hits.items()},
        })
    files.sort(key=lambda f: (f["area"], f["path"]))
    summary = defaultdict(lambda: defaultdict(int))
    for f in files:
        key = "+".join(c for c in f["classes"])
        summary[f["area"]][key] += 1
    mixed = [f["path"] for f in files if "A" in f["classes"] and "B" in f["classes"]]
    only_b = [f["path"] for f in files if "B" in f["classes"] and "A" not in f["classes"] and "K" not in f["classes"]]
    only_a = [f["path"] for f in files if "A" in f["classes"] and "B" not in f["classes"]]
    return {"n_files": len(files), "summary_by_area": {k: dict(v) for k, v in summary.items()},
            "files_with_both_A_and_B": mixed, "files_B_only": only_b, "files_A_only": only_a, "files": files}


if __name__ == "__main__":
    res = scan()
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("files:", res["n_files"])
    print(json.dumps(res["summary_by_area"], indent=1))
    print("B only (verification):")
    for p in res["files_B_only"]:
        if p.startswith("verification/"):
            print("  ", p)
