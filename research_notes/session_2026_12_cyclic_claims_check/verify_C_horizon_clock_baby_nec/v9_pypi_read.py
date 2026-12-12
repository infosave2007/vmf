"""C9: read the PyPI JSON metadata (stored in pypi_meta/, gitignored) and the downloaded sdist/wheel AS DATA.
No downloaded code is imported or executed. Only version, upload time, digest and source lines are recorded."""
import hashlib, json, re
from pathlib import Path
HERE = Path(__file__).resolve().parent
out = {}
for p in ("qdeco-bench", "regbh-bench"):
    d = json.loads((HERE / "pypi_meta" / f"{p}.json").read_text())
    out[p] = {"latest": d["info"]["version"], "yanked": d["info"].get("yanked"),
              "files": [{"version": v, "filename": f["filename"], "upload_time": f["upload_time_iso_8601"],
                         "sha256": f["digests"]["sha256"], "yanked": f["yanked"]}
                        for v, fs in sorted(d["releases"].items()) for f in fs]}
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
lit = HERE / "lit"
out["downloaded_sha256"] = {n: sha(lit / n) for n in ("q032.tar.gz", "q032.whl", "r020.tar.gz")}
want = {f["filename"]: f["sha256"] for p in ("qdeco-bench", "regbh-bench") for f in out[p]["files"]}
out["digests_match"] = {"qdeco_bench-0.3.2.tar.gz": out["downloaded_sha256"]["q032.tar.gz"] == want["qdeco_bench-0.3.2.tar.gz"],
                        "qdeco_bench-0.3.2-py3-none-any.whl": out["downloaded_sha256"]["q032.whl"] == want["qdeco_bench-0.3.2-py3-none-any.whl"],
                        "regbh_bench-0.2.0.tar.gz": out["downloaded_sha256"]["r020.tar.gz"] == want["regbh_bench-0.2.0.tar.gz"]}
src = lit / "q032_sdist" / "qdeco_bench-0.3.2" / "src" / "qdeco_bench" / "decoherence.py"
whl = lit / "q032_wheel" / "qdeco_bench" / "decoherence.py"
lines = src.read_text(encoding="utf-8").splitlines()
start = next(i for i, l in enumerate(lines) if l.startswith("def magnetic_johnson_noise_hz"))
end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("def "))
body = lines[start:end]
out["decoherence_py"] = {
    "sdist_equals_wheel": sha(src) == sha(whl),
    "function_lines": [start + 1, end],
    "coeff_lines": {str(start + 1 + i): l.strip() for i, l in enumerate(body) if re.search(r"coeff\s*=", l)},
    "chi_eff_lines": {str(start + 1 + i): l.strip() for i, l in enumerate(body) if "chi_eff" in l and "=" in l and '"""' not in l and not l.strip().startswith("chi_eff = chi_mag / (1 + chi_mag / 3) (")},
    "old_coefficient_3_over_16pi_present_in_function": any(re.search(r"3(\.0)?\s*/\s*\(?\s*16(\.0)?\s*\*\s*math\.pi", l) for l in body),
}
out["note"] = "0.3.1 is absent from the release list now; the JSON API does not show deleted releases, so 'never uploaded' cannot be proven from it."
(HERE / "v9_pypi_read.json").write_text(json.dumps(out, indent=2) + "\n"); print(json.dumps(out, indent=2))
