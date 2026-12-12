#!/usr/bin/env python3
"""Literature evidence for C5, C6, C7, C8: checks that each quoted fragment is present in the fetched arXiv text.

Fetched files live in lit/ (untrusted data, gitignored, only read as text here).
Run with: python3 -I lit_evidence.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIT = HERE / "lit"


def norm(s):
    return re.sub(r"\s+", " ", s.replace("-\n", "")).strip().lower()


def load(name):
    """layout text plus reading-order text (two-column papers interleave columns in layout mode)"""
    parts = []
    for p in (LIT / name, LIT / name.replace(".txt", ".raw.txt")):
        if p.exists():
            parts.append(norm(p.read_text(encoding="utf-8", errors="replace")))
    return " ".join(parts)


def api_abs(arxiv_id):
    """abstract text from any saved export-API xml in lit/"""
    for f in LIT.glob("*.xml"):
        s = f.read_text(encoding="utf-8", errors="replace")
        for e in re.findall(r"<entry>(.*?)</entry>", s, re.S):
            if ("/abs/" + arxiv_id) in e:
                return norm(re.search(r"<summary>(.*?)</summary>", e, re.S).group(1))
    return ""


E = []  # (claim, arxiv id, source kind, fragment, comment)
E += [
 ("C5", "1502.05944", "abs", "in a steady state the dispersion of observables", "Barato-Seifert: Markov processes on a network, steady state"),
 ("C5", "1502.05944", "abs", "requires at least a cost of $2k_bt/ε^2$", "cost >= 2 k_B T / eps^2, i.e. (mean/sigma)^2 <= Delta S / (2 k_B)"),
 ("C5", "1502.05944", "pdf:1502.05944.txt", "we conjecture that", "general multicyclic case beyond linear response is a CONJECTURE in the 2015 paper"),
 ("C5", "1502.05944", "pdf:1502.05944.txt", "can be proved within linear response theory", "proved only in linear response and for unicyclic networks"),
 ("C5", "1512.02212", "abs", "we prove a linear-response-like bound on the large deviation function for currents in markov jump processes", "general proof (Gingrich et al. 2016) is for Markov jump processes"),
 ("C5", "1512.02212", "abs", "we derive a recently-conjectured uncertainty bound", "confirms the 2015 statement was a conjecture"),
 ("C5", "1609.06704", "abs", "through a detailed analysis of this specific clock model", "Erker et al.: result is for one specific model"),
 ("C5", "1609.06704", "abs", "assuming that quantum machines cannot achieve perfect efficiency at finite power", "generalisation is conditional on an assumption"),
 ("C5", "1609.06704", "pdf:1609.06704.txt", "we then present a conjecture", "the general statement is called a conjecture by the authors"),
 ("C5", "1609.06704", "pdf:1609.06704.txt", "even if the qualitative bound (10) derived in our work represents a fundamental limit for any clock", "authors themselves write 'even if'"),
 ("C5", "1609.06704", "abs", "a system out of thermal equilibrium --- a prerequisite for any system to function as a clock", "qualitative statement: no ticking in equilibrium"),
 ("C5", "1806.05588", "abs", "violate the tur", "quantum coherent systems violate the TUR (Agarwalla-Segal 2018)"),
 ("C5", "2103.07791", "abs", "while the system violates the conventional tur", "three-level maser violates the classical TUR (Kalaee et al. 2021)"),
 ("C5", "1901.10428", "abs", "have so far only been derived for classical markovian systems and can be violated in the quantum regime", "Guarnieri et al. 2019"),
 ("C5", "1610.07960", "abs", "a clock driven by a periodic variation of an external protocol can achieve arbitrary precision at arbitrarily low cost", "Barato-Seifert 2016: non-autonomous classical clocks are not bound"),
 ("C5", "2407.07948", "abs", "achieves clock precision scaling exponentially with entropy dissipation", "Meier et al., Nature Physics 2025: autonomous quantum clock beats the linear bound"),
 ("C5", "2407.07948", "abs", "the ultimate bounds on this relationship are unknown", "no universal bound is known"),
 ("C5", "2407.07948", "pdf:2407.07948.txt", "exponentially surpassing the dissipative tur", "explicit statement"),
 ("C5", "2502.00096", "abs", "even when the dqd is at equilibrium", "Wadhia et al. 2025: time can be estimated from the measurement record with the clockwork at equilibrium; entropy is then paid by the readout"),
 ("C6", "gr-qc/9406019", "abs", "it is determined by the thermodynamical state of the system", "thermal time is defined by the STATE"),
 ("C6", "gr-qc/9406019", "abs", "from a generic thermal physical state", "Tomita-Takesaki modular flow of a generic state"),
 ("C6", "gr-qc/9406019", "pdf:gr-qc_9406019.txt", "any faithful state is a kms state (with inverse temperature β = 1) with respect to the modular automorphism", "every faithful state is an equilibrium (KMS) state of its own modular flow"),
 ("C6", "gr-qc/9406019", "pdf:gr-qc_9406019.txt", "the system is always in an equilibrium state with respect to the thermal time flow", "explicit: equilibrium, no entropy production needed"),
 ("C6", "gr-qc/9406019", "pdf:gr-qc_9406019.txt", "does not imply that evolution is frozen", "authors address exactly the 'equilibrium = no time' worry and reject it"),
 ("C7", "gr-qc/0508093", "pdf:gr-qc_0508093.txt", "the existence of a closed anti-trapped surface in the spacetime implies the presence of an initial singularity", "Farhi-Guth obstacle (Penrose theorem with NEC and a non-compact Cauchy surface), as summarised by Aguirre-Johnson"),
 ("C7", "gr-qc/0508093", "pdf:gr-qc_0508093.txt", "is extraordinarily small", "FGG tunnelling probability"),
 ("C7", "1609.01758", "pdf:1609.01758.txt", "new (baby) universe creation inside a black hole", "Frolov 2016 cites FMM [45,46] in the limiting-curvature context"),
 ("C7", "gr-qc/9612057", "abs", "satisfy the weak energy condition the existence of a regular black hole requires topology change", "Borde 1997: regular black holes can satisfy WEC (hence NEC)"),
 ("C8", "1605.05992", "abs", "we study spatially flat bouncing cosmologies", "LMR: spatially flat"),
 ("C8", "1605.05992", "abs", "in a popular class of generalized galileon theories", "LMR: a subclass (cubic generalized Galileon), not GR and not all Horndeski"),
 ("C8", "1605.05992", "abs", "either are plagued with these instabilities or have singularities", "LMR statement"),
 ("C8", "1605.05992", "abs", "we propose a modified genesis model which evades our no-go argument", "LMR give a loophole themselves"),
 ("C8", "1606.05831", "abs", "the null energy condition can be violated stably in generalized galileon theories", "Kobayashi: stable NEC violation as such is NOT forbidden"),
 ("C8", "1606.05831", "abs", "non-singular models (with flat spatial sections) in general suffer either from gradient instabilities or some kind of pathology in the tensor sector", "Kobayashi statement: flat, whole-history, with a tensor-sector alternative"),
 ("C8", "1606.05831", "pdf:1606.05831.txt", "(assuming flat spatial sections) it follows from the einstein equations that dh/dt ≤ 0", "the NEC argument in GR is stated for flat sections only"),
 ("C8", "1810.01863", "pdf:1810.01863.txt", "it is clear that stable non-singular cosmology is allowed in the case of closed universes", "Akama-Kobayashi 2019: closed universes are outside the no-go"),
 ("C8", "1810.01863", "pdf:1810.01863.txt", "the simplest example is the de sitter solution in closed slicing in general relativity plus a cosmological constant", "footnote 3 of Akama-Kobayashi"),
 ("C8", "1810.01863", "abs", "are unstable in spatially open cases as well as in flat cases", "no-go extended to open, not to closed"),
 ("C8", "1610.04207", "abs", "typical of beyond-horndeski theories", "Creminelli et al.: way out via a beyond-Horndeski operator"),
 ("C8", "1705.06626", "abs", "spatially flat bouncing solution that is non-singular and stable throughout the whole evolution", "Kolevatov et al. 2017 beyond Horndeski"),
 ("C8", "2002.08269", "abs", "can be delicately evaded in dhost extensions", "Ilyas et al. 2020 DHOST bounce"),
 ("C8", "1802.06818", "abs", "the correspondence between a background bounce and violation of null energy condition for dynamical sources is broken", "Boruah et al. 2018 cuscuton bounce"),
 ("C8", "1802.06818", "abs", "in general relativity producing a regular bounce entails violation of null energy condition", "same abstract: the usual (flat) GR statement"),
 ("C8", "1911.06040", "abs", "cuscuton gravity", "Quintin-Yoshida 2020: cuscuton bounce perturbations stable"),
 ("C8", "1606.08880", "abs", "without encountering any pathologies and maintaining a sub-luminal sound speed", "Ijjas-Steinhardt 2016: stable NEC-violating bounce phase in cubic Galileon"),
]

rows = []
for claim, aid, kind, frag, comment in E:
    text = api_abs(aid) if kind == "abs" else load(kind.split(":", 1)[1])
    rows.append({"claim": claim, "arxiv": aid, "source": "arXiv abstract (export API)" if kind == "abs" else "arXiv PDF text", "fragment": frag,
                 "found_in_fetched_text": norm(frag) in text, "comment": comment})

out = {
    "rows": rows,
    "all_found": all(r["found_in_fetched_text"] for r in rows),
    "not_found": [r for r in rows if not r["found_in_fetched_text"]],
    "from_memory_not_fetched": [
        "Frolov, Markov, Mukhanov, Phys. Rev. D 41, 383 (1990) and Phys. Lett. B 216, 272 (1989): not on arXiv. From memory: the model uses the limiting-curvature hypothesis; the Schwarzschild interior is matched through a thin spacelike layer to a de Sitter phase at the limiting curvature; no scalar inflaton field and no e-fold count from slow roll.",
        "Farhi, Guth, Guven, Nucl. Phys. B 339, 417 (1990): not on arXiv. From memory: thin-wall false-vacuum bubble (de Sitter inside, Schwarzschild outside); classical creation is blocked by the initial singularity (Farhi-Guth 1987, Penrose theorem); the 1990 paper computes quantum tunnelling through the barrier; the false vacuum is that of an inflationary theory, but no inflaton dynamics is solved there.",
        "The numbers '25-60 e-folds' are not from these two papers; they are the usual horizon/flatness requirement (depends on the reheating scale).",
    ],
}
(HERE / "lit_evidence.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("rows", len(rows), "all_found", out["all_found"])
for r in out["not_found"]:
    print("NOT FOUND:", r["claim"], r["arxiv"], r["fragment"])
