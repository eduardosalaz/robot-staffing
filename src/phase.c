/* One operator, repair times that are not exponential: Erlang with K phases (K >= 1), or a mixture of two exponentials (K = 0) whose
   squared coefficient of variation is CV2 > 1.  Failures stay exponential.  A repair that has been started is finished as the same kind.
   The fleet changes only when a teaching repair is completed; robots are added free of charge and removed at cost c.
   Input: D r delta NM c K CV2 mode ; lambda_0..D ; mu_t ; mu_q ; for mode 0 and 1 the fleets N_0..N_D (never shrinking) ;
   for mode 0 also the thresholds by d and N (teach when at most that many robots are broken).
   mode 0: value of the fleets with the given thresholds.  1: with the best repair rule.
   mode 2: best value over all policies of this class; the new fleet may depend on the number of broken robots.
   Output: value starting without robots, first fleet, 1 if the limit NM was reached. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define X 401
static double Kt[X][X], Kq[X][X], at[X], aq[X], H[X][X], y[X][X], b[X];
static double r, de; static int KP; static double CV2;
/* one exponential phase of rate nu after which the state (M, a) is reached: M <- P M, a <- u + P a with failures in between */
static void phase(int N, double lam, double nu, double M[X][X], double *a) {
    for (int n = N; n >= 0; n--) { double f = (N - n) * lam, g = 1 / (de + f + nu);
        for (int m = n; m <= N; m++) M[n][m] = g * (nu * M[n][m] + (n < N ? f * M[n + 1][m] : 0));
        a[n] = g * (N - n - r * N + nu * a[n] + (n < N ? f * a[n + 1] : 0)); }
}
/* M[n][m]: expected discount factor on finishing with m broken after starting with n; a[n]: expected discounted profit on the way */
static void repair(int N, double lam, double mu, double M[X][X], double *a) {
    if (KP) { for (int n = 0; n <= N; n++) { for (int m = n; m <= N; m++) M[n][m] = m == n; a[n] = 0; } for (int j = 0; j < KP; j++) phase(N, lam, KP * mu, M, a); return; }
    double p = .5 * (1 + sqrt((CV2 - 1) / (CV2 + 1))); static double c[X];
    for (int n = 0; n <= N; n++) { for (int m = n; m <= N; m++) M[n][m] = 0; a[n] = 0; }
    for (int i = 0; i < 2; i++) { double w = i ? 1 - p : p; for (int n = 0; n <= N; n++) { for (int m = n; m <= N; m++) y[n][m] = m == n; c[n] = 0; }
        phase(N, lam, 2 * w * mu, y, c); for (int n = 0; n <= N; n++) { for (int m = n; m <= N; m++) M[n][m] += w * y[n][m]; a[n] += w * c[n]; } }
}
/* values v[n], n = 0..N, at moments when a repair may start; nx[j]: value after a teaching repair that leaves j broken (0: no teaching) */
static int solve(int N, double lam, double mt, double mq, const double *nx, int thr, double *v) {
    static int act[X]; static double T[X];
    if (N == 0) { v[0] = 0; return 1; }
    repair(N, lam, mq, Kq, aq); if (nx) { repair(N, lam, mt, Kt, at); for (int n = 1; n <= N; n++) { T[n] = at[n]; for (int m = n; m <= N; m++) T[n] += Kt[n][m] * nx[m - 1]; } }
    for (int n = 1; n <= N; n++) act[n] = nx && (thr < 0 || n <= thr);
    for (int it = 0; it < 200; it++) {
        double f = N * lam; memset(H, 0, sizeof(double) * X * (N + 1));
        H[0][0] = 1; H[0][1] = -f / (de + f); b[0] = (N - r * N) / (de + f);
        for (int n = 1; n <= N; n++) { H[n][n] = 1; b[n] = act[n] ? T[n] : aq[n]; if (!act[n]) for (int m = n; m <= N; m++) H[n][m - 1] -= Kq[n][m]; }
        for (int n = 1; n <= N; n++) { double z = H[n][n - 1] / H[n - 1][n - 1]; if (z != 0) { for (int m = n; m <= N; m++) H[n][m] -= z * H[n - 1][m]; b[n] -= z * b[n - 1]; } }
        for (int n = N; n >= 0; n--) { double s = b[n]; for (int m = n + 1; m <= N; m++) s -= H[n][m] * v[m]; v[n] = s / H[n][n]; }
        if (thr >= 0 || !nx) return 1;
        int ch = 0; for (int n = 1; n <= N; n++) { double q = aq[n]; for (int m = n; m <= N; m++) q += Kq[n][m] * v[m - 1]; int w = T[n] > q; if (w != act[n] && fabs(T[n] - q) > 1e-10 * (1 + fabs(q))) { act[n] = w; ch = 1; } }
        if (!ch) return 1;
    }
    return 0;
}
int main(void) {
    int D, NM, mode, hit = 0; double c; if (scanf("%d %lf %lf %d %lf %d %lf %d", &D, &r, &de, &NM, &c, &KP, &CV2, &mode) != 8 || NM >= X - 1) return 1;
    double *L = malloc(24 * (D + 1)), *T = L + D + 1, *Q = T + D + 1; for (int i = 0; i < 3 * (D + 1); i++) if (scanf("%lf", L + i) != 1) return 1;
    int *F = malloc(4 * (D + 1)), *M = malloc(4L * (D + 1) * (NM + 1));
    if (mode < 2) for (int i = 0; i <= D; i++) if (scanf("%d", F + i) != 1) return 1;
    if (mode == 0) for (int i = 0; i < (D + 1) * (NM + 1); i++) if (scanf("%d", M + i) != 1) return 1;
    if (mode < 2) { static double v[X], w[X]; for (int d = D; d >= 0; d--) { if (d < D && F[d] > F[d + 1]) return 4;
            if (!solve(F[d], L[d], T[d], Q[d], d < D ? w : 0, mode ? -1 : M[d * (NM + 1) + F[d]], v)) return 2; memcpy(w, v, sizeof v); }
        printf("%.12g %d 0\n", w[0], F[0]); return 0; }
    static double V[X][X], G[X][X], v[X];
    for (int d = D; d >= 0; d--) {
        for (int N = 0; N <= NM; N++) { if (!solve(N, L[d], T[d], Q[d], d < D ? G[N] : 0, -1, v)) return 2; memcpy(V[N], v, sizeof v); }
        for (int j = 0; j <= NM; j++) { double up = -1e300, dn = -1e300; for (int N = NM; N >= j; N--) { if (V[N][j] > up) up = V[N][j]; G[N][j] = up; }
            for (int N = j; N <= NM; N++) { if (dn - c * N > G[N][j]) G[N][j] = dn - c * N; if (V[N][j] + c * N > dn) dn = V[N][j] + c * N; } }
        if (d == D) { int bN = 0; for (int N = 0; N <= NM; N++) if (V[N][0] > V[bN][0]) bN = N; hit = bN == NM; }
    }
    int bN = 0; for (int N = 0; N <= NM; N++) if (V[N][0] > V[bN][0]) bN = N;
    printf("%.12g %d %d\n", V[bN][0], bN, hit); return 0;
}
