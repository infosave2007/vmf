"""Search the fetched arXiv texts (untrusted data, read only) for the decisive statements. Output: found / not found."""
import json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
LIT = HERE / "lit"
def norm(s):
    s = s.replace("­", "").replace("-\n", "")
    return re.sub(r"\s+", " ", s)
def load(name):
    return norm((LIT / name).read_text(encoding="utf-8", errors="replace"))
absx = load("abs_all.xml")
checks = [
 ("1502.05944 full text", "bs_raw.txt", ["can be proved within linear response theory", "we conjecture that", "We could not provide a formal proof for arbitrary networks"]),
 ("1512.02212 abstract", "abs_all.xml", ["we prove a linear-response-like bound on the large deviation function for currents in Markov jump processes", "recently-conjectured uncertainty bound"]),
 ("1609.06704 full text", "erker_raw.txt", ["We then present a conjecture, backed up by general ther", "Taking the limit d", "a clock working at Carnot efficiency ticks infinitely slowly"]),
 ("1609.06704 abstract", "abs_all.xml", ["Through a detailed analysis of this specific clock model", "assuming that quantum machines cannot achieve perfect efficiency at finite power", "a prerequisite for any system to function as a clock"]),
 ("2407.07948 abstract", "abs_all.xml", ["the ultimate bounds on this relationship are unknown", "clock precision scaling exponentially with entropy dissipation"]),
 ("2407.07948 full text", "meier_raw.txt", ["fully autonomous quantum clock model", "exponentially surpassing the dissipative TUR"]),
 ("1901.10428 abstract", "abs_all.xml", ["only been derived for classical Markovian systems and can be violated in the quantum regime"]),
 ("1610.07960 abstract", "abs_all.xml", ["can achieve arbitrary precision at arbitrarily low cost"]),
 ("2502.00096 abstract", "abs_all.xml", ["even when the DQD is at equilibrium"]),
 ("gr-qc/9406019 full text", "cr_raw.txt", ["Any faithful state is a KMS state", "the system is always in an equilibrium state with respect to the thermal time flow", "does not imply that evolution is frozen"]),
 ("gr-qc/9406019 abstract", "abs_all.xml", ["it is determined by the thermodynamical state of the system"]),
 ("1605.05992 abstract", "abs_all.xml", ["We study spatially flat bouncing cosmologies", "additional matter that obeys the Null Energy Condition", "We propose a modified Genesis model which evades our no-go argument"]),
 ("1606.05831 abstract", "abs_all.xml", ["The null energy condition can be violated stably in generalized Galileon theories", "non-singular models (with flat spatial sections)"]),
 ("1810.01863 full text", "ak_raw.txt", ["However, the proof assumes spatially flat models", "it is clear that stable non-singular cosmology is allowed in the case of closed universes", "The simplest example is the de Sitter solution in closed slicing"]),
 ("1802.06818 abstract", "abs_all.xml", ["the correspondence between a background bounce and violation of Null Energy Condition for dynamical sources is broken"]),
 ("2002.08269 abstract", "abs_all.xml", ["can be delicately evaded in DHOST extensions"]),
 ("1705.06626 abstract", "abs_all.xml", ["spatially flat bouncing solution that is non-singular and stable throughout the whole evolution"]),
 ("gr-qc/9612057 abstract", "abs_all.xml", ["the existence of a regular black hole requires topology change"]),
 ("gr-qc/0508093 full text", "aj_raw.txt", ["then the existence of a closed anti-trapped surface in the spacetime implies the presence of an initial singularity", "and is extraordinarily small"]),
 ("hep-th/9905177 abstract", "abs_all.xml", ["We conjecture the following entropy bound"]),
 ("0909.3983 abstract", "abs_all.xml", ["S_obs = 3.1+3.0-1.7x10^104 k", "S_CEH = 2.6+-0.3x10^122 k", "S_CEHint = 1.2+1.1-0.7x10^103 k"]),
 ("1609.01758 full text", "fr_raw.txt", ["New (baby) universe creation inside a black hole, discussed in [45, 46]"]),
]
out = {}
for label, fname, quotes in checks:
    txt = load(fname)
    out[label] = {q: (norm(q) in txt) for q in quotes}
out["entropy_word_count_in_gr-qc_9406019"] = len(re.findall(r"entropy", load("cr_raw.txt"), flags=re.I))
out["all_found"] = all(v for k, d in out.items() if isinstance(d, dict) for v in d.values())
(HERE / "v_lit_quotes.json").write_text(json.dumps(out, indent=2) + "\n"); print(json.dumps(out, indent=2))
