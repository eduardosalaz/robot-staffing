/* Policies whose fleet depends only on the number d of teaching repairs, in the exact model with resizing costs.
   Failure and repair rates may depend on d.  Broken robots above target leave when repaired.
   Input per case: D r delta NM cplus cminus mode operators ; lambda_0..lambda_D ; mu_t,0..mu_t,D ; mu_q,0..mu_q,D ; N_0..N_D
   mode 0: value of the given schedule with the best repair rule.  1: same, always teaching.  2: best schedule found by
   coordinate ascent from the given one.  3: upper bound on every such schedule: the fleet chosen
   after a teaching repair may also depend on the number of broken robots (the given schedule is ignored).  Output: value (start: no robots), then the schedule. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define S 801
static double mt,mq,r,de,cp,cm; static int NM,ops;   /* ops: operators, each working on one broken robot */
#define B(n) ((n)<ops?(n):ops)
static double cost(int o,int b,int N){ if(o<N) return cp*(N-o); int a=o-N,z=o-b; return cm*(a<z?a:z); }
static void solve(int N,double lam,const double*Vn,int Nn,int always,double*v,unsigned char*act){
  static double c[S],e[S],T[S]; int n,it;
  if(Vn) for(n=1;n<=NM;n++){ int o=n>N?n:N; T[n]=Vn[n-1]-cost(o,n-1,Nn); }
  act[0]=0; for(n=1;n<=N;n++) act[n]=Vn?2:1;
  for(it=0;it<80;it++){
    for(n=0;n<=N;n++){ double up=(N-n)*lam, rt=B(n)*(act[n]==2?mt:act[n]==1?mq:0), dg=de+up+rt, lo=act[n]==1?B(n)*mq:0, b=(N-n)-r*N+(act[n]==2?B(n)*mt*T[n]:0);
      if(n){dg-=lo*c[n-1]; b+=lo*e[n-1];} c[n]=up/dg; e[n]=b/dg; }
    v[N]=e[N]; for(n=N-1;n>=0;n--) v[n]=e[n]+c[n]*v[n+1];
    if(always) break;
    int ch=0; for(n=1;n<=N;n++){ double a1=mq*(v[n-1]-v[n]),a2=Vn?mt*(T[n]-v[n]):-1e300,cur=act[n]==2?a2:act[n]==1?a1:0,best=cur+1e-11*(1+fabs(v[n])); int b=act[n];
      if(a1>best){best=a1;b=1;} if(a2>best){best=a2;b=2;} if(0>best)b=0; if(b!=act[n]){act[n]=b;ch=1;} }
    if(!ch) break; }
  for(n=N+1;n<=NM;n++){ double k=B(n),x1=(-r*n+k*mq*(v[n-1]-cm))/(de+k*mq),x2=Vn?(-r*n+k*mt*T[n])/(de+k*mt):-1e300;
    if((x2>x1)||(always&&Vn)){v[n]=x2;act[n]=2;}else{v[n]=x1;act[n]=1;} }
}
static void solveT(int N,double lam,const double*Tr,double*v){   /* as solve, with the value after a teaching repair given directly */
  static double z[S]; static unsigned char act[S]; static double c[S],e[S]; int n,it;
  for(n=1;n<=N;n++) act[n]=2; act[0]=0; (void)z;
  for(it=0;it<80;it++){
    for(n=0;n<=N;n++){ double up=(N-n)*lam, rt=B(n)*(act[n]==2?mt:act[n]==1?mq:0), dg=de+up+rt, lo=act[n]==1?B(n)*mq:0, b=(N-n)-r*N+(act[n]==2?B(n)*mt*Tr[n]:0);
      if(n){dg-=lo*c[n-1]; b+=lo*e[n-1];} c[n]=up/dg; e[n]=b/dg; }
    v[N]=e[N]; for(n=N-1;n>=0;n--) v[n]=e[n]+c[n]*v[n+1];
    int ch=0; for(n=1;n<=N;n++){ double a1=mq*(v[n-1]-v[n]),a2=mt*(Tr[n]-v[n]),cur=act[n]==2?a2:act[n]==1?a1:0,best=cur+1e-11*(1+fabs(v[n])); int b=act[n];
      if(a1>best){best=a1;b=1;} if(a2>best){best=a2;b=2;} if(0>best)b=0; if(b!=act[n]){act[n]=b;ch=1;} }
    if(!ch) break; }
  for(n=N+1;n<=NM;n++){ double k=B(n),x1=(-r*n+k*mq*(v[n-1]-cm))/(de+k*mq),x2=(-r*n+k*mt*Tr[n])/(de+k*mt); v[n]=x2>x1?x2:x1; }
}
static void weights(int N,double lam,const unsigned char*act,const double*w,double*wn){
  static double c[S],e[S],x[S]; int n;
  for(n=0;n<=NM;n++){ double up=n<N?(N-n)*lam:0, rt=B(n)*(act[n]==2?mt:act[n]==1?mq:0), dg=de+up+rt, b=w[n], in=n&&n-1<N?(N-n+1)*lam:0;
    if(n){dg-=in*c[n-1]; b+=in*e[n-1];} double ab=n<NM&&act[n+1]==1?B(n+1)*mq:0; c[n]=ab/dg; e[n]=b/dg; }
  x[NM]=e[NM]; for(n=NM-1;n>=0;n--) x[n]=e[n]+c[n]*x[n+1];
  for(n=0;n<=NM;n++) wn[n]=n<NM&&act[n+1]==2?B(n+1)*mt*x[n+1]:0;
}
int main(void){ int D,mode;
  while(scanf("%d %lf %lf %d %lf %lf %d %d",&D,&r,&de,&NM,&cp,&cm,&mode,&ops)==8){
    if(D<0||D>2000000||NM<1||NM>=S) return 1;
    size_t L=(size_t)D+1; double*lam=malloc(L*8),*MT=malloc(L*8),*MQ=malloc(L*8); int*C=malloc(L*4); int d,n,N;
    for(d=0;d<=D;d++) if(scanf("%lf",lam+d)!=1) return 1; for(d=0;d<=D;d++) if(scanf("%lf",MT+d)!=1) return 1; for(d=0;d<=D;d++) if(scanf("%lf",MQ+d)!=1) return 1; for(d=0;d<=D;d++) if(scanf("%d",C+d)!=1) return 1;
    if(mode==3){ static double F[2][S][S],Tr[S]; unsigned char b_[S]; int k=0,m;
      mt=MT[D]; mq=MQ[D]; for(N=0;N<=NM;N++) solve(N,lam[D],0,0,0,F[0][N],b_);
      for(d=D-1;d>=0;d--){ mt=MT[d]; mq=MQ[d]; for(N=0;N<=NM;N++){ for(n=1;n<=NM;n++){ int o=n>N?n:N; double b=-1e300; for(m=0;m<=NM;m++){ double x=F[k][m][n-1]-cost(o,n-1,m); if(x>b)b=x; } Tr[n]=b; }
          solveT(N,lam[d],Tr,F[1-k][N]); } k=1-k; }
      double b=-1e300; for(m=0;m<=NM;m++){ double x=F[k][m][0]-cost(0,0,m); if(x>b)b=x; } printf("%.10g\n",b); fflush(stdout); free(lam);free(MT);free(MQ); free(C); continue; }
    unsigned char*A=malloc(L*S),a[S]; static double V[2][S],v[S]; int k=0,it; double val;
    for(d=D;d>=0;d--){ mt=MT[d]; mq=MQ[d]; solve(C[d],lam[d],d<D?V[k]:0,d<D?C[d+1]:0,mode==1,V[1-k],A+d*S); k=1-k; }
    val=V[k][0]-cost(0,0,C[0]);
    if(mode==2){ double*w=malloc((L+1)*S*8);
      for(it=0;it<60;it++){ memset(w,0,S*8); w[0]=1; for(d=0;d<D;d++){ mt=MT[d]; mq=MQ[d]; weights(C[d],lam[d],A+d*S,w+d*S,w+(d+1)*S); }
        for(d=D;d>=0;d--){ double best=-1e300; mt=MT[d]; mq=MQ[d]; int bn=C[d];
          double sw=0; for(n=0;n<=NM;n++) sw+=w[d*S+n];
          for(int j=-1;j<=NM;j++){ N=j<0?C[d]:j; if(j>=0&&(N==C[d]||sw<=0)) continue;
            solve(N,lam[d],d<D?V[k]:0,d<D?C[d+1]:0,0,v,a); double o=0;
            for(n=0;n<=NM;n++) if(w[d*S+n]>0){ int own=d?(C[d-1]>n+1?C[d-1]:n+1):0; o+=w[d*S+n]*(v[n]-cost(own,n,N)); }
            if(j<0||o>best+1e-11*fabs(best)){best=o;bn=N;memcpy(V[1-k],v,sizeof v);memcpy(A+d*S,a,S);} }
          C[d]=bn; k=1-k; }
        double nv=V[k][0]-cost(0,0,C[0]); if(nv<val-1e-7*fabs(val)) printf("# decrease\n"); int stop=nv<=val+1e-9*fabs(val); val=nv; if(stop) break; }
      free(w); }
    printf("%.10g",val); for(d=0;d<=D;d++) printf(" %d",C[d]); printf("\n"); fflush(stdout); free(lam);free(MT);free(MQ);free(C);free(A); }
  return 0; }
