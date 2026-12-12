#!/usr/bin/env python3
"""Pull verbatim lines from downloaded arXiv sources (untrusted text, read only) into literature_evidence.json."""
import json, os, sys
SRC = sys.argv[1]
def lines(path, a, b, cut=900):
    L = open(os.path.join(SRC, path), errors='replace').read().split('\n')
    return " ".join(" ".join(L[a - 1:b]).split())[:cut]
Q = {
 "hep-th/0505113 Ambjorn-Jurkiewicz-Loll (PRL 95, 171301)": {
    "fictitious_diffusion_time": lines("hep_th_0505113/x/specdimnew.tex", 264, 273),
    "fit": lines("hep_th_0505113/x/specdimnew.tex", 467, 469),
    "numbers": lines("hep_th_0505113/x/specdimnew.tex", 536, 548)},
 "0902.3657 Horava (PRL 102, 161301)": {"formula": lines("0902.3657/x/spe.tex", 60, 68), "infrared": lines("0902.3657/x/spe.tex", 436, 439)},
 "1705.05417 Carlip review": {"cdt_status": lines("1705.05417/x/main.tex", 688, 698)},
 "gr-qc/9702052 Tegmark (CQG 14, L69)": {"n_gt_3": lines("gr_qc_9702052/x/dimensions.tex", 181, 193), "quantum": lines("gr_qc_9702052/x/dimensions.tex", 209, 221),
                                         "n_lt_3": lines("gr_qc_9702052/x/dimensions.tex", 223, 236)},
 "gr-qc/0204061 Vilenkin": {"nothing": lines("gr_qc_0204061/x/hawkingarx.tex", 87, 91), "refs": lines("gr_qc_0204061/x/hawkingarx.tex", 801, 808)},
 "1804.04446 VIP-2 (EPJC 78, 319)": {"superselection": lines("1804.04446/x/vip2run2016.tex", 120, 124), "new_electrons": lines("1804.04446/x/vip2run2016.tex", 131, 134),
                                     "no_theory": lines("1804.04446/x/vip2run2016.tex", 145, 147), "limit": lines("1804.04446/x/vip2run2016.tex", 672, 674)},
 "0810.4886 Marolf (GRG 41, 903)": {"bag_of_gold": lines("0810.4886/x/AdSBH.tex", 125, 141, 1400), "two_options": lines("0810.4886/x/AdSBH.tex", 747, 758, 1200)},
 "hep-th/0203101 Bousso (RMP 74, 825)": {"bekenstein_bound_scope": lines("hep_th_0203101/x/hp.tex", 744, 748), "closed_spaces": lines("hep_th_0203101/x/hp.tex", 1686, 1702, 1300)},
 "0901.3156 Hossenfelder-Smolin (PRD 81, 064009)": {"not_definitive": lines("0901.3156/x/conservative_f.tex", 514, 517, 600),
                                                    "pair_production_argument": lines("0901.3156/x/conservative_f.tex", 547, 550, 1500),
                                                    "eft_reply": lines("0901.3156/x/conservative_f.tex", 580, 580, 900),
                                                    "entropy_bound_reply": lines("0901.3156/x/conservative_f.tex", 540, 541, 700)},
 "1412.8366 Chen-Ong-Yeom (Phys. Rep. 603, 1)": {"friedmon": lines("1412.8366/x/RemnantPublishedVer.tex", 863, 863, 1400)[-520:],
                                                 "markov_refs": lines("1412.8366/x/RemnantPublishedVer.tex", 1346, 1359, 1200),
                                                 "counter_arguments": lines("1412.8366/x/RemnantPublishedVer.tex", 931, 937, 1400),
                                                 "conclusion": lines("1412.8366/x/RemnantPublishedVer.tex", 1142, 1143, 1500)},
 "1607.01721 Evseev-Melichev (PRD 96, 024030)": {"result": lines("1607.01721/x/Article.tex", 89, 89, 500)},
 "2111.03332 Brunner et al. tutorial": {"dde_infinite_dimensional": lines("2111.03332/x/Tutorial_arxiv.tex", 282, 282, 500)},
 "hep-th/0612185 Smolin": {"neutron_star_prediction": lines("hep_th_0612185/x/main.tex", 260, 263, 900)},
}
json.dump(Q, open("literature_evidence.json", "w"), indent=1, ensure_ascii=False)
for k, v in Q.items():
    print("##", k)
    for kk, vv in v.items(): print("  [%s] %s" % (kk, vv[:600]))
