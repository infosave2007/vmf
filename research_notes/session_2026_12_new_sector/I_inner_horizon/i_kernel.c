/* I_inner_horizon: double-null characteristic evolution of the spherically reduced curvature tower (GH: L2 = ell^2 = 1, GR: L2 = 0).
   ds^2 = -e^{2s} du dv + r^2 dOmega^2.  First-order variables: r, s, phi, lam = e^{-2s} r_u, b = r_v, w = phi_u, z = phi_v, c = s_u, d = s_v.
   (lam is evolved instead of a = r_u: near the inner horizon r_u ~ e^{-kappa v} while lam = O(1), so lam keeps RELATIVE accuracy;
    evolving r_u itself leaves an absolute truncation error that acts as a fake outgoing flux after ~15 e-folds.)
   lam_v = psi r (3 L2 psi - 1)/4 - 2 d lam   (from r_uv and the definition).
   Units: G = c = 1, Q = 4 pi G absorbed: phi means sqrt(4 pi G) phi; dust profiles Eu = 4 pi G r^2 T_uu, Ev = 4 pi G r^2 T_vv.
   Equations (derived and checked in i0_field_equations.py), eps = 1 - L2 psi, psi = (1 + 4 e^{-2s} a b)/r^2:
     r_uv   = psi r (3 L2 psi - 1) e^{2s}/4
     phi_uv = -(a z + b w)/r
     s_uv   = e^{2s} psi (1 - 9 L2 psi + 9 L2^2 psi^2)/4 - eps^2 w z + 4 L2 eps^3 e^{-2s} Tuu Tvv,   Tuu = w^2 + Eu/r^2, Tvv = z^2 + Ev/r^2
   Constraints (monitored, not imposed): lam_u + e^{-2s} r Tuu eps^2 = 0,  b_v - 2 d b + r Tvv eps^2 = 0.
   Scheme: first-derivative variables advanced along cell edges by the implicit midpoint rule (a, w, c along v; b, z, d along u),
   r, s, phi by the trapezoid rule along both edges (averaged); predictor + NIT fixed-point correctors; second order.
   Constraint residuals are normalised by |t1|+|t2|+|t3|+|a|/r (resp. |b|/r). */
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct { double X, Y, S, L, a, psi, eps, K, Ric2, Rsc, gphi, Iff, K2; } rhs_t;

static inline rhs_t rhs(double L2, double r, double s, double lam, double b, double w, double z, double d, double Eu, double Ev)
{
    rhs_t o;
    double e2 = exp(2.0 * s), em2 = 1.0 / e2;
    double a = e2 * lam;
    double psi = (1.0 + 4.0 * lam * b) / (r * r);
    double eps = 1.0 - L2 * psi;
    double Tuu = w * w + Eu / (r * r), Tvv = z * z + Ev / (r * r);
    o.psi = psi; o.eps = eps;
    o.a = a;
    o.X = psi * r * (3.0 * L2 * psi - 1.0) * e2 / 4.0;
    o.L = psi * r * (3.0 * L2 * psi - 1.0) / 4.0 - 2.0 * d * lam;
    o.Y = -(a * z + b * w) / r;
    double ff = em2 * Tuu * Tvv;                 /* e^{-2s} Tuu Tvv */
    o.S = e2 * psi * (1.0 - 9.0 * L2 * psi + 9.0 * L2 * L2 * psi * psi) / 4.0 - eps * eps * w * z + 4.0 * L2 * eps * eps * eps * ff;
    /* invariants (on shell) */
    double K2 = 4.0 * em2 * o.S;
    double trS = 4.0 * em2 * o.X / r;
    double DD = r * r * eps * eps * eps * eps * Tuu * Tvv;          /* D_uu D_vv on shell */
    double SS = 8.0 * em2 * em2 * (DD + o.X * o.X) / (r * r);
    o.K2 = K2;
    o.K = 4.0 * K2 * K2 + 4.0 * psi * psi + 8.0 * SS;
    o.Ric2 = 2.0 * K2 * K2 + 4.0 * K2 * trS + 4.0 * SS + 2.0 * (psi + trS) * (psi + trS);
    o.Rsc = 2.0 * K2 + 4.0 * trS + 2.0 * psi;
    o.gphi = -4.0 * em2 * w * z;                                    /* (grad phi)^2 */
    o.Iff = eps * eps * eps * eps * em2 * em2 * Tuu * Tvv;          /* eps^4 e^{-4s} Tuu Tvv */
    return o;
}

/* row0[9*(Nu+1)]: r,s,phi,lam,b,w,z,c,d on v = v0;  col0[9*(Nv+1)]: same on u = u0.
   Eu_n[Nu+1], Ev_n[Nv+1]: dust profiles at nodes.
   lines[nl]: u-indices of recorded lines; out_lines[nl*(Nv+1)*NLV]: per line and v-node: r,s,phi,lam,b,w,z,c,d,M,psi,K,Ric2,gphi,Iff,K2
   out_rows[(Nv)*NRV]: per v-step maxima over the row: maxK, i_at_maxK, maxRic2, max|Rsc|, max|gphi|, max eps^2|gphi|, max Iff, min eps, max Cuu, max Cvv, max rmis, max psi
   final_row[10*(Nu+1)]: last row incl. M.   M_row0[Nu+1] initial M.  Returns 0, or j+1 if NaN appeared at step j. */
#define NLV 16
#define NRV 12
int evolve(double L2, int Nu, int Nv, double du, double dv, const double *row0, const double *col0,
           const double *Eu_n, const double *Ev_n, const double *M_row0, int NIT,
           int nl, const int *lines, double *out_lines, double *out_rows, double *final_row, int i_lo_mon)
{
    int n = Nu + 1;
    double *o = malloc(sizeof(double) * 10 * n), *nw = malloc(sizeof(double) * 10 * n);
    for (int k = 0; k < 9; k++) memcpy(o + k * n, row0 + k * n, sizeof(double) * n);
    memcpy(o + 9 * n, M_row0, sizeof(double) * n);
#define Q(arr, k, i) arr[(k) * n + (i)]
    for (int l = 0; l < nl; l++) {
        int i = lines[l];
        double *p = out_lines + ((size_t)l * (Nv + 1) + 0) * NLV;
        for (int k = 0; k < 10; k++) p[k] = Q(o, k, i);
        rhs_t R0 = rhs(L2, Q(o,0,i), Q(o,1,i), Q(o,3,i), Q(o,4,i), Q(o,5,i), Q(o,6,i), Q(o,8,i), Eu_n[i], Ev_n[0]);
        p[10] = R0.psi; p[11] = R0.K; p[12] = R0.Ric2; p[13] = R0.gphi; p[14] = R0.Iff; p[15] = R0.K2;
    }
    for (int j = 0; j < Nv; j++) {
        for (int k = 0; k < 9; k++) Q(nw, k, 0) = col0[k * (Nv + 1) + j + 1];
        /* M on the initial column: integrate along v */
        {
            double r0 = Q(o,0,0), s0 = Q(o,1,0), a0 = Q(o,3,0), z0 = Q(o,6,0);
            double r1 = Q(nw,0,0), s1 = Q(nw,1,0), a1 = Q(nw,3,0), z1 = Q(nw,6,0);
            double f0 = -2.0 * a0 * (r0 * r0 * z0 * z0 + Ev_n[j]);      /* a0, a1 are lam here */
            double f1 = -2.0 * a1 * (r1 * r1 * z1 * z1 + Ev_n[j + 1]);
            (void)s0; (void)s1;
            Q(nw, 9, 0) = Q(o, 9, 0) + 0.5 * dv * (f0 + f1);
        }
        double mK = 0, mR2 = 0, mRs = 0, mg = 0, meg = 0, mI = 0, mine = 1e300, mCu = 0, mCv = 0, mmis = 0, mpsi = -1e300;
        int iK = 0;
        double Evc = 0.5 * (Ev_n[j] + Ev_n[j + 1]);
        for (int i = 0; i < Nu; i++) {
            double Euc = 0.5 * (Eu_n[i] + Eu_n[i + 1]);
            double q00[9], q10[9], q01[9], q11[9];
            for (int k = 0; k < 9; k++) { q00[k] = Q(o,k,i); q10[k] = Q(o,k,i+1); q01[k] = Q(nw,k,i); q11[k] = q10[k] + q01[k] - q00[k]; }
            rhs_t R;
            double Eu1 = Eu_n[i + 1], Ev1 = Ev_n[j + 1];
            for (int it = 0; it <= NIT; it++) {
                /* v-edge (i+1, j) -> (i+1, j+1): a, w, c ;  u-edge (i, j+1) -> (i+1, j+1): b, z, d.  Midpoint (trapezoid) rule on each edge. */
                rhs_t Rv = rhs(L2, 0.5 * (q10[0] + q11[0]), 0.5 * (q10[1] + q11[1]), 0.5 * (q10[3] + q11[3]), 0.5 * (q10[4] + q11[4]),
                               0.5 * (q10[5] + q11[5]), 0.5 * (q10[6] + q11[6]), 0.5 * (q10[8] + q11[8]), Eu1, Evc);
                rhs_t Ru = rhs(L2, 0.5 * (q01[0] + q11[0]), 0.5 * (q01[1] + q11[1]), 0.5 * (q01[3] + q11[3]), 0.5 * (q01[4] + q11[4]),
                               0.5 * (q01[5] + q11[5]), 0.5 * (q01[6] + q11[6]), 0.5 * (q01[8] + q11[8]), Euc, Ev1);
                q11[3] = q10[3] + dv * Rv.L;  q11[4] = q01[4] + du * Ru.X;
                q11[5] = q10[5] + dv * Rv.Y;  q11[6] = q01[6] + du * Ru.Y;
                q11[7] = q10[7] + dv * Rv.S;  q11[8] = q01[8] + du * Ru.S;
                q11[1] = 0.5 * (q01[1] + 0.5 * du * (q01[7] + q11[7])) + 0.5 * (q10[1] + 0.5 * dv * (q10[8] + q11[8]));
                {
                    double a01 = exp(2.0 * q01[1]) * q01[3], a11 = exp(2.0 * q11[1]) * q11[3];
                    q11[0] = 0.5 * (q01[0] + 0.5 * du * (a01 + a11)) + 0.5 * (q10[0] + 0.5 * dv * (q10[4] + q11[4]));
                }
                q11[2] = 0.5 * (q01[2] + 0.5 * du * (q01[5] + q11[5])) + 0.5 * (q10[2] + 0.5 * dv * (q10[6] + q11[6]));
            }
            R = rhs(L2, 0.25 * (q00[0] + q10[0] + q01[0] + q11[0]), 0.25 * (q00[1] + q10[1] + q01[1] + q11[1]), 0.25 * (q00[3] + q10[3] + q01[3] + q11[3]),
                    0.25 * (q00[4] + q10[4] + q01[4] + q11[4]), 0.25 * (q00[5] + q10[5] + q01[5] + q11[5]), 0.25 * (q00[6] + q10[6] + q01[6] + q11[6]),
                    0.25 * (q00[8] + q10[8] + q01[8] + q11[8]), Euc, Evc);
            for (int k = 0; k < 9; k++) Q(nw, k, i + 1) = q11[k];
            if (!(q11[0] == q11[0]) || !(q11[1] == q11[1])) { free(o); free(nw); return j + 1; }
            /* mass along v at u_{i+1} */
            {
                double f0 = -2.0 * q10[3] * (q10[0] * q10[0] * q10[6] * q10[6] + Ev_n[j]);
                double f1 = -2.0 * q11[3] * (q11[0] * q11[0] * q11[6] * q11[6] + Ev_n[j + 1]);
                Q(nw, 9, i + 1) = Q(o, 9, i + 1) + 0.5 * dv * (f0 + f1);
            }
            if (i >= i_lo_mon) {
                if (R.K > mK) { mK = R.K; iK = i; }
                if (R.Ric2 > mR2) mR2 = R.Ric2;
                if (fabs(R.Rsc) > mRs) mRs = fabs(R.Rsc);
                if (fabs(R.gphi) > mg) mg = fabs(R.gphi);
                if (R.eps * R.eps * fabs(R.gphi) > meg) meg = R.eps * R.eps * fabs(R.gphi);
                if (R.Iff > mI) mI = R.Iff;
                if (R.eps < mine) mine = R.eps;
                if (R.psi > mpsi) mpsi = R.psi;
                /* constraints at cell centre */
                double rc = 0.25 * (q00[0] + q10[0] + q01[0] + q11[0]);
                double Tuu = 0.25 * (q00[5]+q10[5]+q01[5]+q11[5]); Tuu = Tuu * Tuu + Euc / (rc * rc);
                double Tvv = 0.25 * (q00[6]+q10[6]+q01[6]+q11[6]); Tvv = Tvv * Tvv + Evc / (rc * rc);
                double lu = 0.5 * ((q10[3] - q00[3]) + (q11[3] - q01[3])) / du;      /* constraint: lam_u + e^{-2s} r Tuu eps^2 = 0 */
                double sc_ = 0.25 * (q00[1] + q10[1] + q01[1] + q11[1]), lc = 0.25 * (q00[3] + q10[3] + q01[3] + q11[3]);
                double t1 = lu, t3 = exp(-2.0 * sc_) * rc * Tuu * R.eps * R.eps;
                double Cu = fabs(t1 + t3) / (fabs(t1) + fabs(t3) + fabs(lc) / rc);
                double bv = 0.5 * ((q01[4] - q00[4]) + (q11[4] - q10[4])) / dv;
                double dc = 0.25 * (q00[8] + q10[8] + q01[8] + q11[8]), bc = 0.25 * (q00[4] + q10[4] + q01[4] + q11[4]);
                double s1 = bv, s2 = -2.0 * dc * bc, s3 = rc * Tvv * R.eps * R.eps;
                double Cv = fabs(s1 + s2 + s3) / (fabs(s1) + fabs(s2) + fabs(s3) + fabs(bc) / rc);
                if (Cu > mCu) mCu = Cu;
                if (Cv > mCv) mCv = Cv;
                double mis = fabs((q01[0] + 0.5 * du * (exp(2.0 * q01[1]) * q01[3] + exp(2.0 * q11[1]) * q11[3])) - (q10[0] + 0.5 * dv * (q10[4] + q11[4]))) / (fabs(q11[0]));
                if (mis > mmis) mmis = mis;
            }
        }
        double *pr = out_rows + (size_t)j * NRV;
        pr[0] = mK; pr[1] = iK; pr[2] = mR2; pr[3] = mRs; pr[4] = mg; pr[5] = meg; pr[6] = mI; pr[7] = mine; pr[8] = mCu; pr[9] = mCv; pr[10] = mmis; pr[11] = mpsi;
        for (int l = 0; l < nl; l++) {
            int i = lines[l];
            double *p = out_lines + ((size_t)l * (Nv + 1) + j + 1) * NLV;
            for (int k = 0; k < 10; k++) p[k] = Q(nw, k, i);
            rhs_t R0 = rhs(L2, Q(nw,0,i), Q(nw,1,i), Q(nw,3,i), Q(nw,4,i), Q(nw,5,i), Q(nw,6,i), Q(nw,8,i), Eu_n[i], Ev_n[j + 1]);
            p[10] = R0.psi; p[11] = R0.K; p[12] = R0.Ric2; p[13] = R0.gphi; p[14] = R0.Iff; p[15] = R0.K2;
        }
        double *t = o; o = nw; nw = t;
    }
    memcpy(final_row, o, sizeof(double) * 10 * n);
    free(o); free(nw);
    return 0;
}
