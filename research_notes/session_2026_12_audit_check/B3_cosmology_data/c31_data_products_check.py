#!/usr/bin/env python3
"""Claim 3.1: which cosmological data products are really in the repo.
Downloads the upstream files named in the bundle manifests (only from raw.githubusercontent.com,
into the gitignored lit/upstream/) and compares sha256 + array contents with the npz bundles."""
import hashlib, json, os, subprocess, sys
import numpy as np
V = "../../../verification/data/"
UP = "lit/upstream"; os.makedirs(UP, exist_ok=True)
out = {"bundles": {}, "upstream_check": {}}
for name in ("planck2018_plik_lite_lensing_desi_dr2.npz", "act_dr6_v1_pantheon_plus.npz"):
    z = np.load(V + name, allow_pickle=False)
    man = json.loads(str(z["upstream_manifest_json"].item()))
    out["bundles"][name] = {"bytes": os.path.getsize(V + name),
                            "sha256": hashlib.sha256(open(V + name, "rb").read()).hexdigest(),
                            "arrays": {k: list(z[k].shape) for k in z.files if k != "upstream_manifest_json" and not k.startswith("lens_win") and not k.startswith("lens_dwin")},
                            "n_manifest_files": len(man)}
    for key, m in man.items():
        url = m["url"]
        rec = {"url": url, "manifest_bytes": m["bytes"], "manifest_sha256": m["sha256"]}
        if "raw.githubusercontent.com" in url and m["bytes"] < 40_000_000 and "#" not in url:
            dst = os.path.join(UP, key.replace("/", "__"))
            if not os.path.exists(dst):
                r = subprocess.run(["curl", "-sS", "-m", "120", "-A", "research-client", "-o", dst, url, "-w", "%{http_code}"], capture_output=True, text=True)
                rec["http"] = r.stdout.strip()
            if os.path.exists(dst) and os.path.getsize(dst) > 0:
                h = hashlib.sha256(open(dst, "rb").read()).hexdigest()
                rec["downloaded_bytes"] = os.path.getsize(dst); rec["sha256_match"] = (h == m["sha256"])
            else:
                rec["sha256_match"] = None
        else:
            rec["sha256_match"] = None; rec["note"] = "host not fetched (not raw.githubusercontent.com or archive member)"
        out["upstream_check"][f"{name}::{key}"] = rec

# content comparison for DESI (text files) and Plik-lite covariance / data vector
z = np.load(V + "planck2018_plik_lite_lensing_desi_dr2.npz", allow_pickle=False)
cmp = {}
try:
    mean = [l.split() for l in open(f"{UP}/desi_dr2_mean.txt") if not l.startswith("#")]
    cov = np.loadtxt(f"{UP}/desi_dr2_cov.txt")
    cmp["desi_mean_max_abs_diff"] = float(np.max(np.abs(np.array([float(r[1]) for r in mean]) - z["desi_val"])))
    cmp["desi_cov_max_abs_diff"] = float(np.max(np.abs(cov - z["desi_cov"])))
    cmp["desi_qty_equal"] = [r[2] for r in mean] == [str(q) for q in z["desi_qty"]]
except Exception as e:
    cmp["desi_error"] = repr(e)
try:
    cl = np.loadtxt(f"{UP}/data__planck2018_plik_lite__cl_cmb_plik_v22.dat")
    cmp["plik_cl_shape"] = list(cl.shape)
    cmp["plik_X_data_max_abs_diff"] = float(np.max(np.abs(cl[:, 1] - z["plik_X_data"])))
    cmp["plik_X_sig_max_abs_diff"] = float(np.max(np.abs(cl[:, 2] - z["plik_X_sig"])))
    from scipy.io import FortranFile
    f = FortranFile(f"{UP}/data__planck2018_plik_lite__c_matrix_plik_v22.dat", "r")
    c = f.read_reals(dtype=float).reshape((613, 613)); f.close()
    for i in range(613):
        for j in range(i, 613): c[i, j] = c[j, i]
    cmp["plik_cov_max_rel_diff"] = float(np.max(np.abs(c - z["plik_covmat"])) / np.max(np.abs(c)))
    cmp["plik_cov_condition"] = float(np.linalg.cond(z["plik_covmat"]))
except Exception as e:
    cmp["plik_error"] = repr(e)
out["content_comparison"] = cmp
json.dump(out, open("c31_data_products_check.json", "w"), indent=1)
ok = sum(1 for r in out["upstream_check"].values() if r["sha256_match"] is True)
bad = [k for k, r in out["upstream_check"].items() if r["sha256_match"] is False]
nc = [k for k, r in out["upstream_check"].items() if r["sha256_match"] is None]
print("sha256 match:", ok, "mismatch:", bad, "not fetched:", nc)
print(json.dumps(cmp, indent=1))
for k, b in out["bundles"].items(): print(k, b["bytes"], b["n_manifest_files"])
