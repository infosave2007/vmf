// Own Barnes-Hut octree with quadrupoles, isolated sphere, physical coordinates, block time steps (kick-drift-kick), constant physical Plummer softening.
// units: G=1, H=1 at a=1, so mean density 3/(8 pi) at a=1, t=2/3 a^1.5.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <chrono>
using namespace std; typedef double D; typedef float F;
struct Node{D c[3],h; D x[3],m; F q[6]; F r; int b,e; int ch[8]; int nc;};
int N; vector<D> X,V; vector<F> A; vector<D> M_; vector<int> id; vector<signed char> lv; vector<Node> T; D eps,theta; double nint_=0;
static uint64_t spread(uint64_t x){x&=0x1fffff;x=(x|x<<32)&0x1f00000000ffffULL;x=(x|x<<16)&0x1f0000ff0000ffULL;x=(x|x<<8)&0x100f00f00f00f00fULL;x=(x|x<<4)&0x10c30c30c30c30c3ULL;x=(x|x<<2)&0x1249249249249249ULL;return x;}
vector<uint64_t> K; D mp;
int build(int b,int e,int lev,D cx,D cy,D cz,D h){int me=T.size();T.emplace_back();{Node&n=T[me];n.b=b;n.e=e;n.c[0]=cx;n.c[1]=cy;n.c[2]=cz;n.h=h;n.nc=0;n.m=mp*(e-b);}
 D s[3]={0,0,0};
 if(e-b>12&&lev<21){int sh=3*(20-lev),p=b;for(int o=0;o<8;o++){int q=p;{int lo=p,hi=e;while(lo<hi){int m=(lo+hi)/2;if((int)((K[m]>>sh)&7)<=o)lo=m+1;else hi=m;}q=lo;}
   if(q>p){int c=build(p,q,lev+1,cx+((o&4)?h/2:-h/2),cy+((o&2)?h/2:-h/2),cz+((o&1)?h/2:-h/2),h/2);T[me].ch[T[me].nc++]=c;}p=q;}
  Node&n=T[me];for(int i=0;i<n.nc;i++){Node&c=T[n.ch[i]];for(int k=0;k<3;k++)s[k]+=c.m*c.x[k];}for(int k=0;k<3;k++)n.x[k]=s[k]/n.m;D Q[6]={0,0,0,0,0,0};
  for(int i=0;i<n.nc;i++){Node&c=T[n.ch[i]];D d[3]={c.x[0]-n.x[0],c.x[1]-n.x[1],c.x[2]-n.x[2]},r2=d[0]*d[0]+d[1]*d[1]+d[2]*d[2];Q[0]+=c.q[0]+c.m*(3*d[0]*d[0]-r2);Q[1]+=c.q[1]+c.m*(3*d[1]*d[1]-r2);Q[2]+=c.q[2]+c.m*(3*d[2]*d[2]-r2);Q[3]+=c.q[3]+c.m*3*d[0]*d[1];Q[4]+=c.q[4]+c.m*3*d[0]*d[2];Q[5]+=c.q[5]+c.m*3*d[1]*d[2];}
  for(int k=0;k<6;k++)n.q[k]=Q[k];
 }else{Node&n=T[me];for(int i=b;i<e;i++)for(int k=0;k<3;k++)s[k]+=X[3*i+k];for(int k=0;k<3;k++)n.x[k]=s[k]/(e-b);D Q[6]={0,0,0,0,0,0};
  for(int i=b;i<e;i++){D d[3]={X[3*i]-n.x[0],X[3*i+1]-n.x[1],X[3*i+2]-n.x[2]},r2=d[0]*d[0]+d[1]*d[1]+d[2]*d[2];Q[0]+=mp*(3*d[0]*d[0]-r2);Q[1]+=mp*(3*d[1]*d[1]-r2);Q[2]+=mp*(3*d[2]*d[2]-r2);Q[3]+=mp*3*d[0]*d[1];Q[4]+=mp*3*d[0]*d[2];Q[5]+=mp*3*d[1]*d[2];}for(int k=0;k<6;k++)n.q[k]=Q[k];}
 Node&n=T[me];D off=0;for(int k=0;k<3;k++)off+=(n.x[k]-n.c[k])*(n.x[k]-n.c[k]);n.r=2*h/theta+sqrt(off);return me;}
template<class Q> void perm(vector<Q>&v,const vector<int>&o,int m){vector<Q> w(v.size());for(int i=0;i<N;i++)for(int k=0;k<m;k++)w[m*i+k]=v[m*o[i]+k];v.swap(w);}
void tree(){D lo[3]={1e30,1e30,1e30},hi[3]={-1e30,-1e30,-1e30};for(int i=0;i<N;i++)for(int k=0;k<3;k++){lo[k]=min(lo[k],X[3*i+k]);hi[k]=max(hi[k],X[3*i+k]);}
 D L=max({hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]})*1.0001,c[3];for(int k=0;k<3;k++)c[k]=(lo[k]+hi[k])/2;static vector<pair<uint64_t,int>> P;P.resize(N);D s=2097152./L;
 for(int i=0;i<N;i++){uint64_t q[3];for(int k=0;k<3;k++)q[k]=(uint64_t)max(0.,min(2097151.,(X[3*i+k]-c[k]+L/2)*s));P[i]={spread(q[0])<<2|spread(q[1])<<1|spread(q[2]),i};}
 sort(P.begin(),P.end());static vector<int> o;o.resize(N);K.resize(N);for(int i=0;i<N;i++){o[i]=P[i].second;K[i]=P[i].first;}perm(X,o,3);perm(V,o,3);perm(A,o,3);perm(id,o,1);perm(lv,o,1);T.clear();T.reserve(N/2);build(0,N,0,c[0],c[1],c[2],L/2);}
D pot=0;
void group(int g,int lmin,bool wantpot){const Node&G=T[g];bool any=false;for(int i=G.b;i<G.e;i++)if(lv[i]>=lmin){any=true;break;}if(!any)return;
 D ce[3]={0,0,0},lo[3]={1e30,1e30,1e30},hi[3]={-1e30,-1e30,-1e30};for(int i=G.b;i<G.e;i++)for(int k=0;k<3;k++){lo[k]=min(lo[k],X[3*i+k]);hi[k]=max(hi[k],X[3*i+k]);}for(int k=0;k<3;k++)ce[k]=(lo[k]+hi[k])/2;
 static thread_local vector<F> nx,ny,nz,nm,q0,q1,q2,q3,q4,q5,px,py,pz;nx.clear();ny.clear();nz.clear();nm.clear();q0.clear();q1.clear();q2.clear();q3.clear();q4.clear();q5.clear();px.clear();py.clear();pz.clear();static thread_local vector<int> st;st.clear();st.push_back(0);
 while(!st.empty()){const Node&n=T[st.back()];st.pop_back();D d2=0;for(int k=0;k<3;k++){D d=max(0.,max(lo[k]-n.x[k],n.x[k]-hi[k]));d2+=d*d;}
  if(d2>(D)n.r*n.r&&n.e-n.b>1){nx.push_back(n.x[0]-ce[0]);ny.push_back(n.x[1]-ce[1]);nz.push_back(n.x[2]-ce[2]);nm.push_back(n.m);q0.push_back(n.q[0]);q1.push_back(n.q[1]);q2.push_back(n.q[2]);q3.push_back(n.q[3]);q4.push_back(n.q[4]);q5.push_back(n.q[5]);}
  else if(n.nc==0){for(int i=n.b;i<n.e;i++){px.push_back(X[3*i]-ce[0]);py.push_back(X[3*i+1]-ce[1]);pz.push_back(X[3*i+2]-ce[2]);}}
  else for(int i=0;i<n.nc;i++)st.push_back(n.ch[i]);}
 int a=nx.size(),b=px.size();F e2=eps*eps,m=mp;D pp=0;
 for(int i=G.b;i<G.e;i++){if(lv[i]<lmin)continue;F x=X[3*i]-ce[0],y=X[3*i+1]-ce[1],z=X[3*i+2]-ce[2],ax=0,ay=0,az=0,p=0;
  F*__restrict NX=nx.data(),*__restrict NY=ny.data(),*__restrict NZ=nz.data(),*__restrict NM=nm.data(),*__restrict PX=px.data(),*__restrict PY=py.data(),*__restrict PZ=pz.data();F*Q0=q0.data(),*Q1=q1.data(),*Q2=q2.data(),*Q3=q3.data(),*Q4=q4.data(),*Q5=q5.data();
  #pragma GCC ivdep
  for(int j=0;j<b;j++){F dx=PX[j]-x,dy=PY[j]-y,dz=PZ[j]-z,r2=dx*dx+dy*dy+dz*dz+e2,u=1/sqrtf(r2),w=m*u*u*u;ax+=w*dx;ay+=w*dy;az+=w*dz;p+=m*u;}
  #pragma GCC ivdep
  for(int j=0;j<a;j++){F dx=NX[j]-x,dy=NY[j]-y,dz=NZ[j]-z,r2=dx*dx+dy*dy+dz*dz+e2,u=1/sqrtf(r2),u2=u*u,u5=u2*u2*u;F tx=Q0[j]*dx+Q3[j]*dy+Q4[j]*dz,ty=Q3[j]*dx+Q1[j]*dy+Q5[j]*dz,tz=Q4[j]*dx+Q5[j]*dy+Q2[j]*dz,qq=tx*dx+ty*dy+tz*dz,w=NM[j]*u*u2+2.5f*qq*u5*u2;ax+=w*dx-tx*u5;ay+=w*dy-ty*u5;az+=w*dz-tz*u5;p+=NM[j]*u+.5f*qq*u5;}
  A[3*i]=ax;A[3*i+1]=ay;A[3*i+2]=az;pp+=p-m/eps;}
 nint_+=(double)(a+b)*(G.e-G.b);if(wantpot)
 #pragma omp atomic
 pot+=pp;}
vector<int> GR;void groups(int n){if(T[n].e-T[n].b<=40||T[n].nc==0){GR.push_back(n);return;}for(int i=0;i<T[n].nc;i++)groups(T[n].ch[i]);}
void force(int lmin,bool p=false){GR.clear();groups(0);pot=0;
 #pragma omp parallel for schedule(dynamic,16)
 for(size_t i=0;i<GR.size();i++)group(GR[i],lmin,p);}
D energy(D*W=0){fill(lv.begin(),lv.end(),0);force(0,true);D t=0;for(int i=0;i<3*N;i++)t+=V[i]*V[i];t*=.5*mp;if(W)*W=-.5*mp*pot;return t-.5*mp*pot;}
int main(int c,char**v){// in.bin out_prefix eps theta_early theta_late eta tests
 FILE*f=fopen(v[1],"rb");D h[3];if(fread(h,8,3,f)!=3)return 1;N=h[0];mp=h[1];D t=h[2];X.resize(3*N);V.resize(3*N);A.assign(3*N,0);id.resize(N);lv.assign(N,0);if(fread(X.data(),8,3*N,f)!=(size_t)3*N||fread(V.data(),8,3*N,f)!=(size_t)3*N)return 1;fclose(f);for(int i=0;i<N;i++)id[i]=i;
 eps=atof(v[3]);D t1=atof(v[4]),t2=atof(v[5]),eta=atof(v[6]);bool test=c>7&&!strcmp(v[7],"test");auto w0=chrono::steady_clock::now();theta=t1;tree();D W;D E0=energy(&W);printf("E0 %.6g W %.6g N %d\n",E0,W,N);
 if(test){for(D th:{t1,t2}){theta=th;tree();fill(lv.begin(),lv.end(),0);auto q=chrono::steady_clock::now();force(0);D dt=chrono::duration<D>(chrono::steady_clock::now()-q).count();vector<D> er;D rm=0;for(int s=0;s<400;s++){int i=(int)((s+.5)*N/400.);D a[3]={0,0,0};for(int j=0;j<N;j++){D d[3],r2=eps*eps;for(int k=0;k<3;k++){d[k]=X[3*j+k]-X[3*i+k];r2+=d[k]*d[k];}D u=mp/(r2*sqrt(r2));for(int k=0;k<3;k++)a[k]+=u*d[k];}D e=0,n=0;for(int k=0;k<3;k++){e+=(a[k]-A[3*i+k])*(a[k]-A[3*i+k]);n+=a[k]*a[k];}er.push_back(sqrt(e/n));}sort(er.begin(),er.end());printf("theta %.2f median %.2e p90 %.2e max %.2e time %.2f inter %.0f\n",th,er[200],er[360],er[399],dt,nint_/N);nint_=0;}return 0;}
 vector<D> out;for(int i=7;i<c;i++)out.push_back(atof(v[i]));size_t io=0;const int LM=10;long sub=0;force(0);long big=0;
 while(io<out.size()){D a=pow(1.5*t,2./3),Hh=pow(a,-1.5),Dt=.02/Hh,te=2./3*pow(exp(out[io]),1.5);bool last=false;if(t+Dt>=te*(1-1e-12)){Dt=te-t;last=true;}else if(t+1.5*Dt>te)Dt=(te-t)/2;theta=a<.6?t1:t2;
  auto lev=[&](int i){D g=sqrt((D)A[3*i]*A[3*i]+(D)A[3*i+1]*A[3*i+1]+(D)A[3*i+2]*A[3*i+2]);D d=eta*sqrt(eps/(g+1e-30));int l=0;D q=Dt;while(q>d&&l<LM){q/=2;l++;}return l;};
  int L=0;for(int i=0;i<N;i++){lv[i]=lev(i);L=max(L,(int)lv[i]);}for(int i=0;i<N;i++){D q=Dt/(1<<lv[i])/2;for(int k=0;k<3;k++)V[3*i+k]+=q*A[3*i+k];}
  long tick=0,fin=1L<<LM;while(tick<fin){long st=fin>>L;D dt=Dt*st/fin;for(int i=0;i<3*N;i++)X[i]+=dt*V[i];tick+=st;sub++;int l0=LM;while(l0>0&&tick%(fin>>(l0-1))==0)l0--;tree();force(l0);L=0;for(int i=0;i<N;i++){if(lv[i]>=l0){D q=Dt/(1<<lv[i])/2;for(int k=0;k<3;k++)V[3*i+k]+=q*A[3*i+k];if(tick<fin){int l=lev(i);if(l<l0)l=l0;lv[i]=l;q=Dt/(1<<l)/2;for(int k=0;k<3;k++)V[3*i+k]+=q*A[3*i+k];}}L=max(L,(int)lv[i]);}}
  t+=Dt;big++;if(big%10==0){printf("t %.4f ln a %.3f sub %ld L %d wall %.0f\n",t,log(1.5*t)*2/3,sub,L,chrono::duration<D>(chrono::steady_clock::now()-w0).count());fflush(stdout);}
  if(last){vector<signed char> sl=lv;vector<F> sA=A;D E=energy(&W);printf("OUT ln a %.3f E %.6g dE/|W| %.3e sub %ld wall %.0f\n",out[io],E,(E-E0)/fabs(W),sub,chrono::duration<D>(chrono::steady_clock::now()-w0).count());fflush(stdout);char nm[500];snprintf(nm,500,"%s_%.2f.bin",v[2],out[io]);f=fopen(nm,"wb");D hd[3]={(D)N,mp,t};fwrite(hd,8,3,f);vector<D> xo(3*N),vo(3*N);for(int i=0;i<N;i++)for(int k=0;k<3;k++){xo[3*id[i]+k]=X[3*i+k];vo[3*id[i]+k]=V[3*i+k];}fwrite(xo.data(),8,3*N,f);fwrite(vo.data(),8,3*N,f);fclose(f);io++;}}
}
