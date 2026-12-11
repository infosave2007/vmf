# Brief: no-fit closure round (11.12.2026)

Goal set by the user: make NVG converge WITHOUT fitting. That means: every number is derived
from the action and its fixed inputs (W0 = 859 MeV, lambda = 1.05, g_s = M_N/W0, q_phi, g_omega),
pass/fail criteria are written BEFORE computing, and a failure is reported as a failure.

Repository /home/user/vmf. Python: `source /home/user/vmf/.venv-research/bin/activate`.
Do not commit or push. Each task writes into research_notes/session_2026_12_no_fit_closure/<task>/.
ONLY task T5 may edit files under verification/ (and must keep `python3 verification/registry.py`
valid and the affected pytest files passing).

Protocol for every task:
1. First write <task>/declared.json: the exact question, inputs, method, and pass/fail criteria
   with numeric thresholds. Do not change it afterwards (if you must, write declared_v2.json and
   say why).
2. Compute with your own code; save a results JSON and the scripts.
3. Write <task>/REPORT_RU.md in Russian: short sentences, numbers in tables, the verdict against
   the declared criteria, and what remains open.
Context documents: NVG_HANDOFF_FOR_NEXT_AI_2026_12_04_RU.md (theory summary),
NVG_FRONTIERS_46_134_REVIEW_2026_12_11_RU.md (review of new frontiers, list of errors),
research_notes/session_2026_12_time_thread/*.md (bounce, layers, ring), NVG_W0_VACUUM_STABILITY_2026_12_04_RU.md.
Known facts: one-field NVG fails nuclei (m*/M); Bridge8 fails the joint 8-term test (chi2 25.2);
W = 0 is a hilltop; the cuscuton bounce sector is added, not derived; two rho_c conventions differ
by 3.81 (lambda W0^4/4 -> ell = 2.20 km, M_crit = 1.937 Msun; W0^4 -> ell = 1.128 km, 0.99 Msun).
