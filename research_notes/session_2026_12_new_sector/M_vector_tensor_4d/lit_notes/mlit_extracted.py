# Writes mlit_extracted.json: formulas READ in the TeX sources (labels given), plus items DERIVED here.
import json
d = {
 "source": {"paper": "arXiv:2508.00686v2 (TeX source, main text + Supplemental Material), v1 also read (diff + ancillary notebook headings only)",
            "units": "G = c = 1 (footnote 1)"},
 "action_latex": {
   "eq:action": r"S = \frac{1}{16\pi}\int d^4x\,\sqrt{-g}\,\Big( R + \ell^2\,(\mathcal{L}[A]-\mathcal{L}[B]) \Big)",
   "eq:VTtheory": r"\mathcal{L}[W] = 4\,G^{\mu\nu}W_\mu W_\nu + 8\,W_\nu W^\nu\,\nabla_\mu W^\mu + 6\,(W_\nu W^\nu)^2",
   "generalisation (text before eq:newregular)": r"\mathcal{L}[A]-\mathcal{L}[B] \to \mathcal{L}[A]-\kappa\,\mathcal{L}[B]",
   "origin eq:GB-Weyl": r"\tilde{\mathcal{G}}[W]=\mathcal{G}+(d-3)\nabla_\mu J^\mu[W]+(d-3)(d-4)\mathcal{L}_d[W],\ \mathcal{L}_d[W]=4G^{\mu\nu}W_\mu W_\nu+(d-2)(4W^2\nabla_\mu W^\mu+(d-1)W^4),\ J^\mu[W]=8G^{\mu\nu}W_\nu+4(d-2)(W^2+\nabla_\nu W^\nu-W_\nu\nabla^\nu)W^\mu",
   "eq:regularization": r"\mathcal{L}[A]-\mathcal{L}[B]=\lim_{d\to4}\frac{\tilde{\mathcal{G}}[A]-\tilde{\mathcal{G}}[B]}{d-4}",
   "single-vector parent theory, 2504.13084 eq:theory": r"S=\int d^4x\sqrt{-g}\,(R-\alpha\,\mathcal{L}^{VT}_{\mathcal{G}}),\ \mathcal{L}^{VT}_{\mathcal{G}}=4G^{\mu\nu}W_\mu W_\nu+8W^2\nabla_\mu W^\mu+6W^4",
   "generalized Proca functions, 2504.13084 eq:procahorn": r"G_2=-24\alpha X^2,\ G_3=-16\alpha X,\ G_4=1-4\alpha X,\ X=-W_\mu W^\mu/2;\ \text{no } F_{\mu\nu}F^{\mu\nu} \text{ term}",
   "map (derived here)": "alpha_A = -ell^2, alpha_B = +kappa*ell^2"
 },
 "couplings": {"ell": "length; the only coupling of eq:action", "kappa": "dimensionless relative coupling of the generalisation; kappa = 1 is eq:action"},
 "field_dimensions": {"W_mu (A_mu, B_mu)": "1/length", "q_a, q_b": "length (integration constants)", "M": "length (integration constant, ADM mass)"},
 "ansatz": {"metric eq:sphericalsymmetry": r"ds^2=-f(r)dv^2+2\,dv\,dr+r^2 d\Omega^2", "vectors": r"A_\mu dx^\mu=a(r)\,dv,\ B_\mu dx^\mu=b(r)\,dv"},
 "field_equations": {
   "Einstein (SM)": r"G_{\mu\nu}=8\pi(T_{\mu\nu}[A]+T_{\mu\nu}[B]),\ T_{\mu\nu}[A]=\frac{\ell^2}{8\pi}\mathcal{T}_{\mu\nu}[A],\ T_{\mu\nu}[B]=-\frac{\ell^2}{8\pi}\mathcal{T}_{\mu\nu}[B]",
   "vector eq:cov_VF_eqs": r"3W_\alpha W^\alpha W^\mu+W_\alpha G^{\mu\alpha}+2W^\mu\nabla_\alpha W^\alpha-2W_\alpha\nabla^\mu W^\alpha=0,\ W\in\{A,B\}",
   "T_munu": "long expression in the Supplemental Material of 2508.00686 (and Appendix A of 2504.13084); not retyped here, read it from lit/2508.00686/src/main.tex lines 270-273"
 },
 "reduced_system_single_vector_2504.13084": {
   "ansatz eq:metric, eq:ansatzVF": r"ds^2=-N^2 f\,dt^2+dr^2/f+r^2d\Omega^2,\ W=w_0(r)dt+w_1(r)dr",
   "symmetry eq:symmetry": r"w_0^2\to w_0^2+\kappa(2rw_1fN+r^2\kappa+2fN),\ w_1\to w_1+\kappa r/(Nf)",
   "first integral eq:consQuant": r"\frac{d}{dr}\Big[r\Big(1-(1+rw_1)^2f+\frac{r^2w_0^2}{fN^2}\Big)\Big]\equiv\frac{d\mathcal{Q}}{dr}=0",
   "solution eq:sol1": r"f=1-\frac{2(M-Q)}{r}+\frac{r^2}{2\alpha}\Big(1-\sqrt{1+\frac{8\alpha Q}{r^3}}\Big),\ w_0^2=g^2+2cf,\ w_1=g/f,\ g=\frac{1-f}{2r}-\frac{M-Q}{r^2}+cr,\ \mathcal{Q}=2(M-Q),\ X=c",
   "effective Lagrangian": "eq:effLag in Appendix A of 2504.13084 (lit/2504.13084/src/main.tex)"
 },
 "solutions_2508.00686": {
   "eq:VFprofiles": r"a=\frac{r-rf-q_a/2}{2r^2},\ b=\frac{r-rf-q_b/2}{2r^2}",
   "eq:metric_sing": r"f=1-\frac{8Mr^3+\ell^2(q_a^2-q_b^2)}{4r(r^3+(q_a-q_b)\ell^2)}",
   "regularity": "q_b = -q_a",
   "eq:regular_bh": r"f=1-\frac{2Mr^2}{r^3+2q_a\ell^2}",
   "Hayward": "q_a = M (text after eq:regular_bh)",
   "eq:qacrit": r"q_a=\frac{16}{27}\frac{M^3}{\ell^2}",
   "eq:regular_extremal": r"f=1-\frac{2Mr^2}{r^3+\frac{32}{27}M^3},\ \text{single degenerate horizon } r=4M/3",
   "eq:newregular (kappa != 1, q_b=-q_a/sqrt(kappa))": r"f=1-\frac{MQ}{r\lambda}-\frac{r^2}{2\lambda M^2}\Big(1-\sqrt{(1+\tfrac{2M^3Q}{r^3})^2-\tfrac{8\lambda M^3}{r^3}}\Big),\ Q\equiv\frac{q_a\ell^2(1+\sqrt\kappa)}{2M^3},\ \lambda\equiv\frac{(1-\kappa)\ell^2}{M^2}",
   "eq:alphaBH": r"\max\{\lambda,0\}<Q\le Q_{crit}=\frac{1}{27}(8+9\lambda+(4+3\lambda)^{3/2}),\ -1<\lambda<4;\ Q=Q_{crit}\text{ extremal}",
   "eq:gravastar (Q=lambda)": r"f=1-2M/r\ (r\ge M(2\lambda)^{1/3}),\ f=1-r^2/(\lambda M^2)\ \text{otherwise}",
   "total stress tensor (SM)": r"T^t{}_t=T^r{}_r=-\frac{3\ell^2q_aM}{2\pi(r^3+2q_a\ell^2)^2},\ T^\theta{}_\theta=T^\varphi{}_\varphi=\frac{3\ell^2q_aM(r^3-q_a\ell^2)}{\pi(r^3+2q_a\ell^2)^3}"
 },
 "couplings_vs_integration_constants": {"couplings": ["ell", "kappa"], "integration_constants": ["M", "q_a", "q_b"]},
 "derived_here": {
   "Hayward scale": "ell_H^2 = q_a*ell^2/M ; Hayward with the theory's ell needs q_a = M, q_b = -M for each object",
   "extremal family": "ell_H = 4M/(3*sqrt(3)) for every M; q_a/M = (M/M_crit)^2 with M_crit = 3*sqrt(3)*ell/4",
   "q_a as first integral": "q_a = 2*Q_A with Q the radial first integral of 2504.13084 eq:consQuant (checked: mlit_derived_numbers.json)",
   "A=B": "if A_mu = B_mu the total stress tensor vanishes identically (kappa = 1): GR",
   "FLRW single vector": "vector equation = -24*alpha*A0*(A0+H)^2 = 0 (from eq. cosmo3 of 2511.22798 with n=2 functions); double root at A0 = -H",
   "FLRW two vectors (extrapolated)": "H^2 + (s_A*alpha_A + s_B*alpha_B) H^4 = 8 pi rho/3, s in {0,1}: GR if both on or both off; H^2 - ell^2 H^4 if only A on; H^2 + kappa ell^2 H^4 if only B on",
   "mass term": "a term mu^2 W^2 in the action adds mu^2 W^mu to eq:cov_VF_eqs; on the solution W^mu = a(r) d/dr != 0 although W^2 = 0, so the solution is not preserved",
   "near-extremal": "at fixed q_a, M -> M + dM gives kappa_-+ = -+ (3/4) sqrt(dM/M) / M"
 },
 "journal_status_checked_2026-12-12": {
   "2508.00686": "v1 1 Aug 2025, v2 26 Mar 2026; comment: 'Accepted for publication in Physical Review D Letters'; no journal reference and no DOI on the abs page",
   "2602.16773": "v1 18 Feb 2026, v2 3 Jun 2026; comment: 'published version'; related DOI 10.1103/6x2z-qbkh; no journal-reference line on the abs page"
 }
}
json.dump(d, open(__file__.replace('.py', '.json'), 'w'), indent=1, ensure_ascii=False)
print('ok', len(json.dumps(d)))
