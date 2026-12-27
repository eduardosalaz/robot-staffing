/* Steady-state recursion (2) for S operators who share a fleet. Failure and repair rates may depend on d.
   Input: D r delta S NM ; lambda_0..lambda_D ; mu_t,0..mu_t,D ; mu_q,0..mu_q,D.  Output, one line for each d: W_d, best fleet, rate of teaching repairs, V(d).
   Each busy operator's choice enters the optimality equations separately, so in each state all of them may make the same choice. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define X 900
static double mt,mq,lam; static int S;
/* average reward R + W a for N robots: policy iteration. Returns R and a of the best rule. */
static double gain(int N,double W,double*R,double*a){
  static double lp[X],p[X],f[X]; static unsigned char t[X]; int n,it; double g=0; for(n=0;n<=N;n++) t[n]=1;
  for(it=0;it<100;it++){ double mx=0,z=0; lp[0]=0; for(n=0;n<N;n++){ int b=n+1<S?n+1:S; lp[n+1]=lp[n]+log((N-n)*lam/(b*(t[n+1]?mt:mq))); if(lp[n+1]>mx)mx=lp[n+1]; }
    for(n=0;n<=N;n++){p[n]=exp(lp[n]-mx);z+=p[n];} *R=*a=0; for(n=0;n<=N;n++){ int b=n<S?n:S; p[n]/=z; double x=n&&t[n]?b*mt:0; *R+=p[n]*(N-n); *a+=p[n]*x; f[n]=N-n+W*x; } g=*R+W**a;
    /* losses h(n-1)-h(n) from partial sums, taken from the side with less probability */
    double lo=0,cl=0,tot=0; int ch=0; static double hi[X+1]; hi[N+1]=0; for(n=N;n>=0;n--) hi[n]=hi[n+1]+(f[n]-g)*p[n];
    for(n=1;n<=N;n++){ lo+=(f[n-1]-g)*p[n-1]; cl+=p[n-1]; double s=cl<.5?lo:-hi[n], fl=p[n-1]*(N-n+1)*lam; if(fl<1e-280) continue; double D=s/fl; double y=mt*W-(mq-mt)*D; int c=y>1e-11*(1+mt*W)?1:y<-1e-11*(1+mt*W)?0:t[n]; if(c!=t[n]){t[n]=c;ch=1;} }
    if(!ch) break; }
  return g; }
int main(void){ int D,NM; double r,de; if(scanf("%d %lf %lf %d %d",&D,&r,&de,&S,&NM)!=5||NM>=X-1) return 1; double*L=malloc((D+1)*8),*MT=malloc((D+1)*8),*MQ=malloc((D+1)*8),*o=malloc((D+1)*32),V=0; int d,N,it;
  for(d=0;d<=D;d++) if(scanf("%lf",L+d)!=1) return 1; for(d=0;d<=D;d++) if(scanf("%lf",MT+d)!=1) return 1; for(d=0;d<=D;d++) if(scanf("%lf",MQ+d)!=1) return 1;
  for(d=D;d>=0;d--){ lam=L[d]; mt=MT[d]; mq=MQ[d]; double nx=V,W=0,R,a,br=0,ba=0; int bn=0; if(d==D){ double b=0; for(N=1;N<=NM;N++){ double g=gain(N,0,&R,&a)-r*N; if(g>b){b=g;bn=N;} } V=b/de; o[4*d]=0;o[4*d+1]=bn;o[4*d+2]=0;o[4*d+3]=V; continue; }
    double v=0; for(it=0;it<200;it++){ double b=0; bn=0;br=0;ba=0; W=nx-v; for(N=1;N<=NM;N++){ double g=gain(N,W,&R,&a)-r*N; if(g>b){b=g;bn=N;br=R-r*N;ba=a;} }
      double nv=(br+ba*nx)/(de+ba); if(nv<=v+1e-12*(1+fabs(v))) break; v=nv; }
    V=v; o[4*d]=nx-v;o[4*d+1]=bn;o[4*d+2]=ba;o[4*d+3]=V; }
  for(d=0;d<=D;d++) printf("%.15g %d %.15g %.15g\n",o[4*d],(int)o[4*d+1],o[4*d+2],o[4*d+3]); return 0; }
