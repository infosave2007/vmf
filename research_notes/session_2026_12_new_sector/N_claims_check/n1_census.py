#!/usr/bin/env python3
"""N1 census: which repo texts/scripts make claims that depend on the black-hole INTERIOR
(regular, stable core) and which use only the EXTERIOR metric. Read-only keyword census.
Usage: python -I n1_census.py /home/user/vmf  -> writes n1_census.json next to this script."""
import json, re, sys
from pathlib import Path

ROOT = Path(sys.argv[1])
OUT = Path(__file__).resolve().parent / "n1_census.json"

INTERIOR = {
    "bounded_curvature_core": r"Kretschmann|Кречман|24\s*/\s*(\\ell|ell|ℓ|l)\s*\^?\{?4|de[ -]Sitter core|regular[- ]core|регулярн\w+ ядр|singularity[- ]free|non-?singular|несингулярн|geodesic(ally)? complet|геодезическ\w+ полн",
    "remnant": r"remnant|остат(ок|ка|ки|ков)\b",
    "page_curve": r"Page[- ]curve|Page time|кривая Пейджа|кривой Пейджа|\bQES\b|quantum extremal|island formula|unitar\w+ evaporat",
    "baby_universe": r"baby[- ]univers|дочерн\w+ [Вв]селенн|M_baby|M_\{?\\?(rm|text)?\{?baby",
    "bounce_inside": r"white[- ]hole|бел\w+ дыр|interior bounce|bounce inside|bounc\w+ (inside|interior|core)|black[- ]hole bounce|BH bounce|airbag",
    "echo": r"\becho(es)?\b|эхо",
    "inner_horizon": r"inner horizon|Cauchy horizon|mass inflation|внутренн\w+ горизонт|горизонт\w* Коши|kappa_-|\\kappa_\{?-",
    "horizonless": r"horizonless|без горизонта|безгоризонт|superspinar",
}
EXTERIOR = {
    "lvk_census": r"GWTC|277|282 (unique|real)|census|перепис",
    "spin_isco": r"\bISCO\b|a_max|a_\{?\\?(rm|text)?\{?max|continuum[- ]fitting|Cyg X-?1|GRS ?1915",
    "shadow": r"shadow|\bEHT\b|тень",
    "qpo": r"\bQPO|HFQPO",
    "ringdown": r"ringdown|\bQNM|quasi-?normal|звон",
    "ppn_solar": r"Cassini|\bPPN\b|perihelion|перигели|LAGEOS|GP-B",
}
BH_CONTEXT = r"Hayward|black[- ]hole|чёрн\w+ дыр|черн\w+ дыр|horizon|горизонт"

def scan(p):
    try:
        t = p.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None
    if not re.search(BH_CONTEXT, t, flags=re.I):
        return None
    rec = {"interior": {}, "exterior": {}}
    for k, pat in INTERIOR.items():
        n = len(re.findall(pat, t, flags=re.I))
        if n: rec["interior"][k] = n
    for k, pat in EXTERIOR.items():
        n = len(re.findall(pat, t, flags=re.I))
        if n: rec["exterior"][k] = n
    rec["hayward"] = len(re.findall(r"Hayward|Хейворд", t))
    return rec

groups = {
    "preprints": sorted(list((ROOT/"preprints").glob("*.tex")) + list((ROOT/"preprints").glob("*.md"))),
    "article": sorted(list((ROOT/"article").glob("*.md")) + list((ROOT/"article").glob("*.tex"))),
    "papers": sorted([p for p in (ROOT/"papers").rglob("*") if p.suffix in (".md", ".tex")]),
    "root_reports": sorted(ROOT.glob("*.md")),
    "reports": sorted([p for p in (ROOT/"reports").rglob("*.md")]),
    "docs": sorted([p for p in (ROOT/"docs").rglob("*.md")]),
    "verification_py": sorted((ROOT/"verification").glob("*.py")),
}
res = {}
for g, files in groups.items():
    res[g] = {"n_files_scanned": len(files), "files": {}}
    for p in files:
        r = scan(p)
        if r is None: continue
        if not r["interior"] and not r["exterior"]: continue
        res[g]["files"][str(p.relative_to(ROOT))] = r
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
for g, d in res.items():
    fi = [f for f, r in d["files"].items() if r["interior"]]
    fe = [f for f, r in d["files"].items() if r["exterior"] and not r["interior"]]
    print(g, "scanned", d["n_files_scanned"], "with BH context+hits", len(d["files"]), "interior-hit", len(fi), "exterior-only", len(fe))
