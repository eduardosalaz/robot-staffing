/* The fleet may change at any moment: best profit by policy iteration over (n, N) at each learning stage, or the profit of a given plan.
   Input: D r delta NM c S given ; lambda_0..D ; mu_t ; mu_q ; if given = 1 also the plan: fleet N_d, then the repair threshold by d and N.
   c: cost of removing a robot (adding is free).  Output: optimal value at (0, 0), number of policy steps.
   States are ordered by N and then n, so every action links states at most NM + 1 apart.  The matrix is a weakly dominant M-matrix: no pivoting. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define ID(n, N) ((N) * ((N) + 1) / 2 + (n))
int main(void) {
    int D, NM, S, given; double r, de, cm; if (scanf("%d %lf %lf %d %lf %d %d", &D, &r, &de, &NM, &cm, &S, &given) != 7) return 1;
    double *L = malloc(8 * 3 * (D + 1)), *T = L + D + 1, *Q = T + D + 1; for (int i = 0; i < 3 * (D + 1); i++) if (scanf("%lf", L + i) != 1) return 1;
    int k = ID(0, NM + 1), b = NM + 1, w = 2 * b + 1, steps = 0; double *A = malloc(8L * k * w), *v = calloc(k, 8), *nx = calloc(k, 8), *h = malloc(8 * k); int *act = malloc(4 * k);
    for (int N = 0; N <= NM; N++) for (int n = 0; n <= N; n++) act[ID(n, N)] = n > 0;
    int *F = malloc(4 * (D + 1)), *M = malloc(4L * (D + 1) * b); if (given) { for (int i = 0; i <= D; i++) if (scanf("%d", F + i) != 1) return 1; for (int i = 0; i < (D + 1) * b; i++) if (scanf("%d", M + i) != 1) return 1; }
    for (int d = D; d >= 0; d--) {
        if (given) for (int N = 0; N <= NM; N++) for (int n = 0; n <= N; n++) act[ID(n, N)] = N < F[d] ? 3 : N > F[d] && n < N ? 4 : n == 0 ? 0 : n <= M[d * b + N] && d < D ? 2 : 1;
        for (int it = 0;; it++) {
            if (it > 500) return 2;
            memset(A, 0, 8L * k * w); steps++;
            for (int N = 0; N <= NM; N++) for (int n = 0; n <= N; n++) {
                int i = ID(n, N), a = act[i]; double *R = A + (long)i * w + b, f = (N - n) * L[d], o = n < S ? n : S;
                if (a == 3) { R[0] = 1; R[ID(n, N + 1) - i] = -1; h[i] = 0; }
                else if (a == 4) { R[0] = 1; R[ID(n, N - 1) - i] = -1; h[i] = -cm; }
                else { double m = a == 1 ? o * Q[d] : a == 2 ? o * T[d] : 0; R[0] = de + f + m; if (n < N) R[1] = -f; h[i] = N - n - r * N; if (a == 1) R[-1] -= m; if (a == 2) h[i] += m * nx[i - 1]; }
            }
            for (int i = 0; i < k; i++) { double *P = A + (long)i * w + b; int e = i + b < k ? i + b : k - 1;
                for (int j = i + 1; j <= e; j++) { double *R = A + (long)j * w + b; double z = R[i - j]; if (z == 0) continue; z /= P[0]; double *R2 = R + i - j; for (int t = 1; t <= b; t++) R2[t] -= z * P[t]; h[j] -= z * h[i]; } }
            for (int i = k - 1; i >= 0; i--) { double *P = A + (long)i * w + b, s = h[i]; for (int t = 1; t <= b && i + t < k; t++) s -= P[t] * v[i + t]; v[i] = s / P[0]; }
            if (given) break;
            double mx = 0; for (int i = 0; i < k; i++) if (fabs(v[i]) > mx) mx = fabs(v[i]);
            double tol = 1e-9 * (1 + mx * de) + 1e-10, worst = 0, jump = 0; int same = 1;
            for (int N = 0; N <= NM; N++) for (int n = 0; n <= N; n++) {
                int i = ID(n, N), na = act[i]; double f = (N - n) * L[d], o = n < S ? n : S, g0 = N - n - r * N + (n < N ? f * (v[i + 1] - v[i]) : 0) - de * v[i];
                double g1 = n ? g0 + o * Q[d] * (v[i - 1] - v[i]) : g0, g2 = n && d < D ? g0 + o * T[d] * (nx[i - 1] - v[i]) : -1e300, g = fmax(g0, fmax(g1, g2));
                double u = N < NM ? v[ID(n, N + 1)] - v[i] : -1e300, x = n < N ? v[ID(n, N - 1)] - cm - v[i] : -1e300, j = fmax(u, x);
                if (g > tol) na = n == 0 || g0 >= fmax(g1, g2) ? 0 : g1 >= g2 ? 1 : 2;
                if (j > 1e-9 * (1 + fabs(v[i]))) na = u >= x ? 3 : 4;
                if (na != act[i]) same = 0, act[i] = na; if (g > worst) worst = g; if (j > jump) jump = j;
            }
            if (same) { if (worst > 1e-7 * (1 + mx * de) || jump > 1e-7 * (1 + mx)) return 3; break; }
        }
        memcpy(nx, v, 8 * k);
    }
    printf("%.17g %d\n", v[0], steps); return 0;
}
