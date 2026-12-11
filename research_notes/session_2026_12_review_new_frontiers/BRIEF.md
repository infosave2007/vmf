# Brief: independent review of upstream Frontiers 46-134 (Dec 2026)

Repository: /home/user/vmf (already merged with upstream master, HEAD f18bb6d).
Python: `source /home/user/vmf/.venv-research/bin/activate` (numpy, scipy, pytest, sympy).
Write scratch files ONLY under research_notes/session_2026_12_review_new_frontiers/<your group id>/.
Do NOT edit any other file in the repository. Do not commit or push.

## The theory (NVG / VMF)
Complex scalar Phi = W e^{i theta}/sqrt2 with local U(1); U = lambda (W^2 - W0^2)^2 / 4,
W0 = 859 MeV, lambda = 1.05, M* = g_s W, m_A = q_phi W (Stueckelberg-like vector), g_omega = 10.12.
Hayward-type regular core with rho_c = U_W(0) = 1.429e11 MeV^4, ell = 2.2017 km,
M_crit = 1.9369 Msun. The author runs many "frontier" audits, each a script
verification/nvg_frontierNN_*.py with a *_results.json and a test in
verification/test_nvg_cycleXX_frontiers.py. Cycle reports (Russian) are in docs/unified/,
papers in preprints/PaperNN_*.tex.

## What earlier independent checks already established (do not re-derive; use as context)
- One-field NVG fails nuclei: needs m*/M <= 0.66, gets >= 0.836; 16O 1p spin-orbit splitting
  ~ 19.83 - 22.62 m*/M MeV, too small.
- Author's two-field Bridge8 EOS fails a pre-registered 8-term joint likelihood
  (J0740 M,R; J0030; J0437; J0614; GW170817 Lambda~; S2(0.10); E_PNM(0.10)): chi2 = 25.2, p = 0.0015.
  "Bridge8-Soft" (L=48, J=31.5) reaches chi2 = 13.1 but was tuned on the same test (p = 0.041,
  J0614 still at z = -2.59). All 18 published RMF sets fail J0614.
- W = 0 is a maximum of U (tachyonic, 880 MeV); no in-action stabilization; no observable
  connection to "baby universes".
- A software spin-off (qdeco-bench) was built from Frontiers 111/125/126/129/130/134.
  An audit found: CSL heuristic low by up to 5x for R >> r_c; blackbody emission used sphere volume
  instead of R^3 (4 pi/3 too large); magnetic Johnson-noise formula dimensionally wrong with an
  arbitrary 1e-8 superconducting factor; RK4 Lindblad mislabelled "CPTP"; small 2D cavity gives
  <r> = 0.510 +- 0.005 (not GOE 0.5307); hard-coded 4 K floor. Upstream commit 46b3c5f claims to
  fix "decoherence physics in F74/F79/F111".

## Review protocol (what a "discovery" must survive)
1. Read the claim in the cycle report / paper, then read the script and its results JSON.
2. Run the script or its test (time-box ~3 min each; if slow, read the code instead and say so).
3. Classify each claim:
   - NEW_PREDICTION: a number derived from W0, lambda, g's etc. with no parameter fitted to the
     target, that could be measured and is not already standard physics;
   - REPRODUCTION: reproduces textbook / published results (useful, but not a discovery of NVG);
   - FIT_OR_CIRCULAR: target used to set a parameter, or result true by construction
     (e.g. "pass" thresholds chosen after the fact, hand-inserted numbers, asserted constants);
   - MATH_CLAIM: claimed theorem/proof (Navier-Stokes, Yang-Mills mass gap, Riemann ...): check
     whether it is a proof, a numerical illustration of a modified/regularized problem, or neither;
   - PRACTICAL: engineering/application claim (fusion, batteries, haloscope, datacenter ...):
     check numbers against physics and against the literature you know;
   - EXCLUDED / WRONG: contradicts data or contains a physics/maths error.
4. Look for red flags: tests that only assert values stored in the same script, "passed" flags
   computed from tolerances chosen to pass, real-data claims that do not actually load data
   (check verification/data/*.json and whether the script reads them), unit errors, factor-of-2
   or 4 pi errors, priors tuned to data, look-elsewhere effects, overstated significance.
5. Be concrete: quote file:line, numbers you reproduced, the command you ran.
Be fair: say clearly when something is correct and genuinely interesting.
Output language for free text: Russian is fine but keep numbers and file names exact.
