// Short-range tree part of an own TreePM code, block time steps, periodic unit box, total mass 1, 4 pi G rho_mean = 1.5.
// g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <parallel/algorithm>
#include <omp.h>
typedef double d; typedef float f; typedef int64_t L; using std::vector;
static int N; static vector<d> X, P; static vector<int> ID; static vector<signed char> LV; static vector<f> A;   // A: short-range acceleration of the last evaluation
struct Node { f c[3]; f lo[3], hi[3]; f m; int first, cnt, skip; bool leaf; };       // DFS order
static vector<Node> T; static vector<int> G; static d rcut, rs; static f Gm; static f co[24]; static int deg; static int LEAF = 16, GRP = 192; static L inter;
static inline uint64_t sp(uint64_t x) { x &= 0x1fffff; x = (x|x<<32)&0x1f00000000ffffULL; x = (x|x<<16)&0x1f0000ff0000ffULL; x = (x|x<<8)&0x100f00f00f00f00fULL; x = (x|x<<4)&0x10c30c30c30c30c3ULL; x = (x|x<<2)&0x1249249249249249ULL; return x; }
static vector<uint64_t> K;
static int rec(int a, int b, int lev, bool ing) {
  int i = T.size(); T.push_back(Node()); T[i].first = a; T[i].cnt = b-a; bool gg = !ing && b-a <= GRP; if (gg) G.push_back(i);
  if (b-a <= LEAF || lev == 21) T[i].leaf = true;
  else { T[i].leaf = false; while (lev < 20 && (K[a]>>(3*(20-lev))) == (K[b-1]>>(3*(20-lev)))) lev++; int s = 3*(20-lev), p = a; while (p < b) { uint64_t q = K[p]>>s; int e = std::upper_bound(K.begin()+p, K.begin()+b, ((q+1)<<s)-1)-K.begin(); rec(p, e, lev+1, ing||gg); p = e; } }
  T[i].skip = T.size(); return i; }
static void refit() {
  int n = T.size();
#pragma omp parallel for schedule(static, 4096)
  for (int i = 0; i < n; i++) if (T[i].leaf) { Node &t = T[i]; d c[3] = {0, 0, 0}, lo[3] = {9, 9, 9}, hi[3] = {-9, -9, -9}; for (int j = t.first; j < t.first+t.cnt; j++) for (int k = 0; k < 3; k++) { d x = X[3*j+k]; c[k] += x; lo[k] = std::min(lo[k], x); hi[k] = std::max(hi[k], x); }
    for (int k = 0; k < 3; k++) { t.c[k] = c[k]/t.cnt; t.lo[k] = lo[k]; t.hi[k] = hi[k]; } t.m = t.cnt; }
  for (int i = n-1; i >= 0; i--) if (!T[i].leaf) { Node &t = T[i]; d c[3] = {0, 0, 0}; f lo[3] = {9, 9, 9}, hi[3] = {-9, -9, -9}; for (int j = i+1; j < t.skip; j = T[j].skip) for (int k = 0; k < 3; k++) { c[k] += (d)T[j].c[k]*T[j].m; lo[k] = std::min(lo[k], T[j].lo[k]); hi[k] = std::max(hi[k], T[j].hi[k]); }
    t.m = t.cnt; for (int k = 0; k < 3; k++) { t.c[k] = c[k]/t.cnt; t.lo[k] = lo[k]; t.hi[k] = hi[k]; } }
}
extern "C" {
void init(int n, const d *x, const d *p, const int *id, d rs_, d rcut_, const d *c, int dg) { N = n; X.assign(x, x+3*(L)n); P.assign(p, p+3*(L)n); ID.assign(id, id+n); LV.assign(n, 0); A.assign(3*(L)n, 0); rs = rs_; rcut = rcut_; Gm = 1.5/(4*M_PI)/n; deg = dg; for (int i = 0; i <= dg; i++) co[i] = c[i]; }
d *px() { return X.data(); } d *pp() { return P.data(); } int *pid() { return ID.data(); } f *pa() { return A.data(); } signed char *plv() { return LV.data(); }
L ninter() { L r = inter; inter = 0; return r; }
void build() {
  K.resize(N); vector<std::pair<uint64_t, int>> q(N);
#pragma omp parallel for
  for (int i = 0; i < N; i++) { uint64_t c[3]; for (int k = 0; k < 3; k++) { d &x = X[3*i+k]; x -= std::floor(x); if (x >= 1) x = 0; c[k] = x*2097152.; } q[i] = {sp(c[0])<<2|sp(c[1])<<1|sp(c[2]), i}; }
  __gnu_parallel::sort(q.begin(), q.end());
  vector<d> a(3*(L)N); vector<f> af(3*(L)N); vector<int> ii(N); vector<signed char> lv(N);
#pragma omp parallel for
  for (int i = 0; i < N; i++) { int j = q[i].second; K[i] = q[i].first; for (int k = 0; k < 3; k++) { a[3*i+k] = X[3*j+k]; af[3*i+k] = A[3*j+k]; } ii[i] = ID[j]; lv[i] = LV[j]; }
  X.swap(a); ID.swap(ii); LV.swap(lv); A.swap(af);
#pragma omp parallel for
  for (int i = 0; i < N; i++) for (int k = 0; k < 3; k++) a[3*i+k] = P[3*(L)q[i].second+k];
  P.swap(a); T.clear(); G.clear(); T.reserve(N/2); rec(0, N, 0, false); refit(); }
// acceleration of particles with level >= lmin; eps comoving
void force(int lmin, d eps, d theta) {
  f e2 = eps*eps, rc = rcut, rc2 = rcut*rcut, irc = 2/rcut, th2 = theta*theta; L tot = 0; int ng = G.size();
#pragma omp parallel reduction(+:tot)
  { vector<f> xx, yy, zz, mm; xx.reserve(65536); 
#pragma omp for schedule(dynamic, 32)
    for (int g = 0; g < ng; g++) { Node &q = T[G[g]]; int na = 0; d lo[3] = {9, 9, 9}, hi[3] = {-9, -9, -9};
      for (int i = q.first; i < q.first+q.cnt; i++) if (LV[i] >= lmin) { na++; for (int k = 0; k < 3; k++) { lo[k] = std::min(lo[k], X[3*i+k]); hi[k] = std::max(hi[k], X[3*i+k]); } }
      if (!na) continue; d C[3]; f h[3]; for (int k = 0; k < 3; k++) { C[k] = (lo[k]+hi[k])/2; h[k] = (hi[k]-lo[k])/2; }
      xx.clear(); yy.clear(); zz.clear(); mm.clear(); int i = 0, n = T.size();
      while (i < n) { const Node &t = T[i]; f s2 = 0, dc2 = 0, sz = 0; f dx[3]; for (int k = 0; k < 3; k++) { f c = (t.lo[k]+t.hi[k])*.5f, w = (t.hi[k]-t.lo[k])*.5f; f z = (f)(c-C[k]); z -= std::rint(z); f u = std::fabs(z)-w-h[k]; if (u > 0) s2 += u*u; sz = std::max(sz, 2*w); z = (f)(t.c[k]-C[k]); z -= std::rint(z); dx[k] = z; u = std::fabs(z)-h[k]; if (u > 0) dc2 += u*u; }
        if (s2 > rc2) { i = t.skip; continue; }
        if (t.cnt > 1 && sz*sz < th2*dc2) { xx.push_back(dx[0]); yy.push_back(dx[1]); zz.push_back(dx[2]); mm.push_back(t.m); i = t.skip; continue; }
        if (t.leaf) { for (int j = t.first; j < t.first+t.cnt; j++) { d z[3]; for (int k = 0; k < 3; k++) { z[k] = X[3*j+k]-C[k]; z[k] -= std::rint(z[k]); } xx.push_back(z[0]); yy.push_back(z[1]); zz.push_back(z[2]); mm.push_back(1.f); } i = t.skip; continue; }
        i++; }
      int M = xx.size(); const f *a = xx.data(), *b = yy.data(), *c = zz.data(), *w = mm.data(); tot += (L)M*na;
      for (int j = q.first; j < q.first+q.cnt; j++) if (LV[j] >= lmin) { f x = X[3*j]-C[0], y = X[3*j+1]-C[1], z = X[3*j+2]-C[2], ax = 0, ay = 0, az = 0;
#pragma omp simd reduction(+:ax, ay, az)
        for (int l = 0; l < M; l++) { f u = a[l]-x, v = b[l]-y, s = c[l]-z; f r2 = u*u+v*v+s*s; f r = sqrtf(r2), q_ = std::min(r*irc-1.f, 1.f); f F = co[12]; F = F*q_+co[11]; F = F*q_+co[10]; F = F*q_+co[9]; F = F*q_+co[8]; F = F*q_+co[7]; F = F*q_+co[6]; F = F*q_+co[5]; F = F*q_+co[4]; F = F*q_+co[3]; F = F*q_+co[2]; F = F*q_+co[1]; F = F*q_+co[0]; f i2 = 1.f/(r2+e2); f k = r2 < rc2 ? w[l]*F*i2*sqrtf(i2) : 0.f; ax += k*u; ay += k*v; az += k*s; }
        A[3*j] = Gm*ax; A[3*j+1] = Gm*ay; A[3*j+2] = Gm*az; } } }
  inter += tot; }
void kick(int lmin, const d *w) {                                       // w[level]: interval of int dt/a
#pragma omp parallel for
  for (int i = 0; i < N; i++) if (LV[i] >= lmin) for (int k = 0; k < 3; k++) P[3*i+k] += w[(int)LV[i]]*A[3*i+k]; }
void drift(d w) {
#pragma omp parallel for
  for (L i = 0; i < 3*(L)N; i++) X[i] += w*P[i]; }
void do_refit() { refit(); }
// levels for particles whose step ends now (level>=lmin); step of level l = D/2^l; may go to a coarser level only if the tick allows it (>=lmin). returns the largest level
int levels(int lmin, d D, d c2, int lmax) {                              // dt^2 = c2/|A|
  int mx = 0;
#pragma omp parallel for reduction(max:mx)
  for (int i = 0; i < N; i++) { if (LV[i] >= lmin) { d a = std::sqrt((d)A[3*i]*A[3*i]+(d)A[3*i+1]*A[3*i+1]+(d)A[3*i+2]*A[3*i+2]); d dt = std::sqrt(c2/(a+1e-30)); int l = lmin; while (l < lmax && D/(1<<l) > dt) l++; LV[i] = l; } mx = std::max(mx, (int)LV[i]); }
  return mx; }
void deposit(f *g, int n) { std::memset(g, 0, sizeof(f)*(size_t)n*n*n); 
  for (int i = 0; i < N; i++) { int a[3], b[3]; f u[3]; for (int k = 0; k < 3; k++) { d x = X[3*i+k]; x -= std::floor(x); x *= n; int j = (int)x; u[k] = x-j; a[k] = j%n; b[k] = (j+1)%n; }
    for (int s = 0; s < 8; s++) { size_t q = ((size_t)(s&4 ? b[0] : a[0])*n+(s&2 ? b[1] : a[1]))*n+(s&1 ? b[2] : a[2]); g[q] += (s&4 ? u[0] : 1-u[0])*(s&2 ? u[1] : 1-u[1])*(s&1 ? u[2] : 1-u[2]); } } }
// kick with the mesh force: four point difference of the potential
void pmkick(const f *g, int n, d w) { d c1 = w*n*2./3, c2 = w*n/12.;
#pragma omp parallel for
  for (int i = 0; i < N; i++) { int a[3]; f u[3]; for (int k = 0; k < 3; k++) { d x = X[3*i+k]; x -= std::floor(x); x *= n; int j = (int)x; u[k] = x-j; a[k] = j%n; } d F[3] = {0, 0, 0};
    for (int s = 0; s < 8; s++) { int e[3] = {(a[0]+(s>>2))%n, (a[1]+(s>>1&1))%n, (a[2]+(s&1))%n}; f W = (s&4 ? u[0] : 1-u[0])*(s&2 ? u[1] : 1-u[1])*(s&1 ? u[2] : 1-u[2]);
      for (int k = 0; k < 3; k++) { auto at = [&](int o) { int q[3] = {e[0], e[1], e[2]}; q[k] = (q[k]+o+n)%n; return (d)g[((size_t)q[0]*n+q[1])*n+q[2]]; }; F[k] -= W*(c1*(at(1)-at(-1))-c2*(at(2)-at(-2))); } }
    for (int k = 0; k < 3; k++) P[3*i+k] += F[k]; } }
void pmpot(const f *g, int n, d *o) { d s0 = 0;
#pragma omp parallel for reduction(+:s0)
  for (int i = 0; i < N; i++) { int a[3]; f u[3]; for (int k = 0; k < 3; k++) { d x = X[3*i+k]; x -= std::floor(x); x *= n; int j = (int)x; u[k] = x-j; a[k] = j%n; } for (int s = 0; s < 8; s++) s0 += (s&4 ? u[0] : 1-u[0])*(s&2 ? u[1] : 1-u[1])*(s&1 ? u[2] : 1-u[2])*(d)g[((size_t)((a[0]+(s>>2))%n)*n+(a[1]+(s>>1&1))%n)*n+(a[2]+(s&1))%n]; }
  *o = s0; }
// short-range potential energy per unit mass (sum over a subset of every st-th group) and the term with r dF/dr of the softening
void srpot(d eps, d theta, int st, d *o) { f rc2 = rcut*rcut, th2 = theta*theta; d W = 0, V = 0; L cnt = 0; int ng = G.size();
#pragma omp parallel for schedule(dynamic, 16) reduction(+:W, V, cnt)
  for (int g = 0; g < ng; g += st) { Node &q = T[G[g]]; for (int j = q.first; j < q.first+q.cnt; j++) { cnt++; const d *C = &X[3*j]; int i = 0, n = T.size(); 
      auto ad = [&](d r2, d m) { d r = std::sqrt(r2), e = std::sqrt(r2+eps*eps), z = m*std::erfc(r/2/rs); W -= z/e; V -= z*(1/e-r2/(e*e*e)); };
      while (i < n) { const Node &t = T[i]; f s2 = 0, sz = 0; d dc2 = 0; for (int k = 0; k < 3; k++) { f c = (t.lo[k]+t.hi[k])*.5f, w = (t.hi[k]-t.lo[k])*.5f; f z = (f)(c-C[k]); z -= std::rint(z); f u = std::fabs(z)-w; if (u > 0) s2 += u*u; sz = std::max(sz, 2*w); d y = t.c[k]-C[k]; y -= std::rint(y); dc2 += y*y; }
        if (s2 > rc2) { i = t.skip; continue; } if (t.cnt > 1 && sz*sz < th2*dc2) { ad(dc2, t.m); i = t.skip; continue; }
        if (t.leaf) { for (int l = t.first; l < t.first+t.cnt; l++) if (l != j) { d r2 = 0; for (int k = 0; k < 3; k++) { d y = X[3*l+k]-C[k]; y -= std::rint(y); r2 += y*y; } ad(r2, 1); } i = t.skip; continue; } i++; } } }
  o[0] = W*Gm/cnt; o[1] = V*Gm/cnt; }
}
