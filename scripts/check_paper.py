"""Independent checks of the results in "Staffing a Repair Queue That Learns". Run: python scripts/check_paper.py (a few minutes)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from model import *

rng = np.random.default_rng(11)


def random_rates(q, n):
    """In two thirds of the cases, repair rates that rise with the stage: a pair (mu_t, mu_q) with mu_q/mu_t between 1.05 and about q."""
    if rng.random() < 1 / 3: return q
    mt = rng.uniform(.4, 1.5) * np.cumprod(np.r_[1, 1 + rng.uniform(0, .3, n - 1)]); mq = mt * 0
    for d in range(n): mq[d] = max(mt[d] * (1 + (q - 1) * rng.uniform(.3, 1)), 1.05 * mt[d], mq[d - 1] if d else 0)
    return mt, mq


# 1. The cost of adding a robot is the same as a higher rent; 2. the bound of Theorem 3, also with costs far above cbar and with fleets that shrink
err = viol = shrink = cases = 0; worst = 0
while cases < 400 or shrink < 25:
    D, NM = int(rng.integers(1, 7)), int(rng.integers(2, 6))
    q, r0, H = rng.uniform(1.2, 6), rng.uniform(.05, .6), 10 ** rng.uniform(.7, 2.5)
    lam = np.sort(rng.uniform(.05, 1.5, D + 1))[::-1]; cp, cm = rng.uniform(0, 4, 2); r = r0 + cp / H; q = random_rates(q, D + 1); mu0 = stage(q, 0)[0]
    if r >= 1: continue
    V, P = steady(lam, q, r, 1 / H, NM); N = np.array([0] + [p[0] for p in P]); down = np.maximum(-np.diff(N), 0).sum(); up = np.maximum(np.diff(N), 0).sum()
    if cases >= 400 and not down: continue
    cases += 1; shrink += down > 0
    if cases <= 150:
        a, I, _ = solve_exact(lam, q, r0, 1 / H, NM, cp, cm); err = max(err, abs(a[I[0, 0]] - optimum(lam, q, r, H, NM, cp + cm)) / (1 + abs(a[I[0, 0]])))
    W = np.r_[np.diff(V), 0.]; assert W.min() > -1e-9
    cb = max(hvals(lam[d], W[d], stage(q, d), NM, 0, 0)[1] for d in range(D + 1))
    for m in (1., 30.):
        c = m * cb; h = [hvals(lam[d], W[d], stage(q, d), NM, 0., c) for d in range(D + 1)]
        Hm = max(np.nanmax(abs(x[0])) for x in h); Tm = sum(np.nanmax(abs(h[d + 1][0] - h[d][0])) for d in range(D))
        E = max((V[d] / H - (h[d][2] - r * np.arange(NM + 1))).max() for d in range(D + 1))
        bound = sum(bound_parts([x[0] for x in h])) + cb * up + (c + E / mu0) * down
        loss = optimum(lam, q, r, H, NM, c) - value(lam, q, r, H, NM, c, N[1:], [x[3] for x in h])
        viol += not (-1e-6 <= loss <= bound + 1e-9); worst = max(worst, loss / max(bound, 1e-12))
print(f"rent equivalence: largest relative error {err:.1e}; Theorem 3: {cases} settings ({shrink} with shrinking fleets), two costs each, {viol} violations, largest loss/bound {worst:.2f}")

# 3. Proposition 3: the certificate never proves a wrong fleet
n = ok = ext = 0
for _ in range(6000):
    q, A, r = rng.uniform(1.2, 4), 10 ** rng.uniform(-.5, 1.1), rng.uniform(.05, .95); w = rng.uniform(0, 1) * (q - 1)
    F, c = certified(w, A, q, r)
    if c:
        M = F + int(2 * q * A) + 8; g = [0.] + [fixed(N, 1 / A, q, w * A)[0] - r * N for N in range(1, M)]
        n += 1; ok += g[F] >= max(g) - 1e-9
print(f"Proposition 3: {n} certified fleets with w < q-1, {ok} optimal")

# 4. Proposition 4: limits for long horizons, random learning curves
gap = 0
for _ in range(40):
    D = int(rng.integers(1, 6)); q, r = rng.uniform(1.2, 4), rng.uniform(.1, .7); lam = np.sort(rng.uniform(.1, 1., D + 1))[::-1]
    g = [max(running(N, q / l) - r * N for N in range(40)) for l in (lam[-2], lam[-1])]
    if g[1] < g[0] + .02: continue
    NM = cap(lam, q, r); H = 3e6; V, _ = steady(lam, q, r, 1 / H, NM); w, _ = patient(lam, q, r); gap = max(gap, abs(np.diff(V) * lam[:-1] - w).max())
print(f"Proposition 4: largest gap between w_d at a horizon of 3,000,000 and its limit {gap:.4f}")

# 5. Proposition 5: several operators, solved by policy iteration over how many teach and how many repair quickly
bad = conc = lossb = 0
for _ in range(400):
    S, N = int(rng.integers(1, 6)), int(rng.integers(1, 13)); q, lam = rng.uniform(1.1, 4), 10 ** rng.uniform(-1.3, .5)
    w = (q - 1) * (1 + rng.uniform(0, 2) * (rng.random() < .7)); W = w / lam
    acts = [[(a, b) for a in range(min(n, S) + 1) for b in range(min(n, S) + 1 - a)] for n in range(N + 1)]; pi = [(min(n, S), 0) for n in range(N + 1)]
    while True:
        M = np.zeros((N + 2, N + 2)); y = np.zeros(N + 2); M[N + 1, 0] = 1
        for n in range(N + 1):
            a, b = pi[n]; up, dn = (N - n) * lam, a + q * b; M[n, N + 1] = 1; M[n, n] += up + dn; y[n] = N - n + W * a
            if up: M[n, n + 1] -= up
            if dn: M[n, n - 1] -= dn
        h = np.linalg.solve(M, y); G = h[-1]; new = []
        for n in range(N + 1):
            s = lambda x: W * x[0] + ((x[0] + q * x[1]) * (h[n - 1] - h[n]) if n else 0); k = max(acts[n], key=s); new.append(k if s(k) > s(pi[n]) + 1e-9 * (1 + W) else pi[n])
        if new == pi: break
        pi = new
    D_ = h[:N] - h[1:N + 1]; lossb += not (-W - 1e-8 <= D_.min() and D_.max() <= 1 / lam + 1e-8)
    bad += abs(G - (1 + w) * running(N, 1 / lam, S)) > 1e-7 * (1 + G)
    e = [eta(k, 1 / lam, S) for k in range(1, N + 12)]; conc += (np.diff(e) > 1e-10).any()
print(f"Proposition 5: 400 settings, always teaching not optimal in {bad}, losses out of range in {lossb}, output not concave in {conc}")

# 6. Parts (ii) to (iv) of Proposition 3 never prove a wrong comparison with N_0
n = np.zeros(3, int); wrong = 0
for k in range(3000):
    q, A, r = rng.uniform(1.02 if k % 2 else 1.2, 1.5 if k % 2 else 4), 10 ** rng.uniform(-.5, 1.1), rng.uniform(.05, .95); w = rng.uniform(0, 1.5) * (q - 1) + (rng.uniform(0, 1) if k % 4 == 1 else 0)
    N0 = largest(lambda k: eta(k, q * A), r); o = compare_today(w, A, q, r); n += o
    if any(o):
        g = np.array([0.] + [fixed(N, 1 / A, q, w * A)[0] - r * N for N in range(1, N0 + int(2 * max(q, 1 + w) * A) + 8)]); b = np.flatnonzero(g >= g.max() - 1e-11)
        wrong += (o[0] and b.max() > N0) or (o[1] and b.max() >= N0) or (o[2] and b.min() <= N0)
print(f"Proposition 3(ii) to (iv): proved in {n[0]}, {n[1]} and {n[2]} of 3000 cases, {wrong} wrong")

# 7. The bracket for learning-only fleets against all schedules; 8. the recursion for teams against a policy iteration in which operators may choose differently
import itertools
viol = 0
for _ in range(40):
    D, NM = int(rng.integers(1, 4)), 3; q, r, H, c = rng.uniform(1.2, 4), rng.uniform(.05, .8), 10 ** rng.uniform(.5, 2), rng.uniform(0, 2); lam = np.sort(rng.uniform(.05, 1.5, D + 1))[::-1]; q = random_rates(q, D + 1)
    best = max(schedule(lam, T, q, r, H, NM, c, 0)[0] for T in itertools.product(range(NM + 1), repeat=D + 1)); viol += not best - 1e-7 <= schedule(lam, [0] * (D + 1), q, r, H, NM, c, 3)[0] <= optimum(lam, q, r, H, NM, c) + 1e-7
def best_rule(N, S, lam, mu, W):
    mt, mq = mu
    acts = [[(a, b) for a in range(min(n, S) + 1) for b in range(min(n, S) + 1 - a)] for n in range(N + 1)]; pi = [(min(n, S), 0) for n in range(N + 1)]
    while True:
        M = np.zeros((N + 2, N + 2)); y = np.zeros(N + 2); M[N + 1, 0] = 1
        for n, (a, b) in enumerate(pi):
            up, dn = (N - n) * lam, mt * a + mq * b; M[n, N + 1] = 1; M[n, n] += up + dn; y[n] = N - n + W * mt * a
            if up: M[n, n + 1] -= up
            if dn: M[n, n - 1] -= dn
        h = np.linalg.solve(M, y); new = []
        for n in range(N + 1):
            s = lambda x: W * mt * x[0] + ((mt * x[0] + mq * x[1]) * (h[n - 1] - h[n]) if n else 0); k = max(acts[n], key=s); new.append(k if s(k) > s(pi[n]) + 1e-9 * (1 + W) else pi[n])
        if new == pi: return h[-1]
        pi = new
e = 0; mixed = 0
for _ in range(60):
    S, NM = int(rng.integers(1, 5)), 10; q, r, H = rng.uniform(1.2, 4), rng.uniform(.1, .7), 10 ** rng.uniform(1, 3); lam = np.sort(rng.uniform(.1, 1.2, 2))[::-1]; q = random_rates(q, 2); m0, m1 = stage(q, 0), stage(q, 1)
    W, N, a = team(lam, q, r, H, S, NM); g = max([0.] + [running(k, m1[1] / lam[1], S) - r * k for k in range(1, NM + 1)])
    e = max(e, abs((g - W[0] / H) - max([0.] + [best_rule(k, S, lam[0], m0, W[0]) - r * k for k in range(1, NM + 1)]))); mixed += 0 < W[0] * lam[0] < m0[1] / m0[0] - 1
print(f"learning-only bracket: 40 cases, {viol} violations; recursion for teams: largest error {e:.1e} in 60 cases ({mixed} with w < q-1)")

# 9. Time to finish learning against simulation
lam, mu = robots("nut", 3, 2.); lam = lam[::8]; q = mu[0][::8], mu[1][::8]; r, H = .5, 1000; NM = cap(lam, q, r); V, W, N, rules, _ = plan_of(lam, q, r, H, NM); t = learning_time(lam, q, N, rules); z = []
for _ in range(4000):
    d = n = 0; s = 0.
    while d < len(lam) - 1:
        up, m = (N[d] - n) * lam[d], rules[d][N[d]]; (mt, mq) = stage(q, d); dn = 0 if n == 0 else mt if n <= m else mq; s += rng.exponential(1 / (up + dn))
        if rng.random() * (up + dn) < up: n += 1
        else: d += n <= m; n -= 1
    z.append(s)
print(f"time to finish learning: {t:.2f}, simulated {np.mean(z):.2f} +- {1.96 * np.std(z) / 4000 ** .5:.2f}")

# 10. schedule.c with several operators and growing fleets, against value iteration in which operators may choose differently
e = 0
for _ in range(25):
    S, D = int(rng.integers(2, 4)), int(rng.integers(1, 4)); q, r, H = rng.uniform(1.2, 4), rng.uniform(.1, .6), 10 ** rng.uniform(.3, .9); lam = np.sort(rng.uniform(.1, 1.2, D + 1))[::-1]; T = np.sort(rng.integers(1, 7, D + 1)); q = random_rates(q, D + 1); nxt = None
    for d in range(D, -1, -1):
        N = T[d]; v = np.zeros(N + 1); mt, mq = stage(q, d); top = N * lam[d] + S * mq
        acts = [[(a, b) for a in range((min(n, S) if nxt is not None else 0) + 1) for b in range(min(n, S) + 1 - a)] for n in range(N + 1)]
        for _ in range(int(40 * H * top)):
            new = np.array([max((N - n - r * N + (N - n) * lam[d] * v[min(n + 1, N)] + (a * mt * nxt[n - 1] if a else 0) + (b * mq * v[n - 1] if b else 0) + (top - (N - n) * lam[d] - a * mt - b * mq) * v[n]) / (top + 1 / H) for a, b in acts[n]) for n in range(N + 1)])
            stop = abs(new - v).max() < 1e-10; v = new
            if stop: break
        nxt = v
    e = max(e, abs(v[0] - schedule(lam, T, q, r, H, 7, 1., 0, S)[0]) / (1 + abs(v[0])))
print(f"several operators in the exact queue: largest relative error {e:.1e} in 25 cases")


# 11. The proof of Theorem 3 step by step: every error term from its own linear system, for plans that remove robots
def totals(lam, q, r, H, NM, c, target, rules, h, G, V):
    """Expected discounted B_1..B_4, profit, and plain expected time and number of repairs while the fleet is above its target (V[d][N], h[d][N][n])."""
    S, I = index(NM); K = len(S); nx = ny = None
    for d in range(len(lam) - 1, -1, -1):
        (mt, mq) = stage(q, d); A, b, Y = np.zeros((K, K)), np.zeros((K, 5)), np.zeros((K, 1)); C = np.zeros((K, K))
        for j, (n, N) in enumerate(S):
            t = target(d, N)
            if t != N and (t > N or n < N):
                o = I[n, N + 1] if t > N else I[n, N - 1]; pay = 0 if t > N else c; M = S[o][1]
                A[j, j] = C[j, j] = 1; A[j, o] = C[j, o] = -1; b[j, 0] = -pay; b[j, 4] = V[d][M] + h[d][M, n] - V[d][N] - h[d][N, n] - pay; continue
            up = (N - n) * lam[d]; teach = d < len(lam) - 1 and 0 < n <= rules[d][N]; rt = 0 if n == 0 else mt if teach else mq
            A[j, j] = 1 / H + up + rt; C[j, j] = up + rt + 1e-7
            b[j, 0] = N - n - r * N; b[j, 1] = G[d][N] - r * N - V[d][N] / H; b[j, 3] = -h[d][N, n] / H; Y[j, 0] = t < N
            if up: A[j, I[n + 1, N]] -= up; C[j, I[n + 1, N]] -= up
            if teach: b[j] += mt * nx[I[n - 1, N]]; b[j, 2] += mt * (h[d + 1][N, n - 1] - h[d][N, n - 1]); Y[j] += mt * ny[I[n - 1, N]]
            elif n: A[j, I[n - 1, N]] -= mq; C[j, I[n - 1, N]] -= mq
        nx, ny = np.linalg.solve(A, b), np.linalg.solve(C, Y)
    return nx[I[0, 0]], ny[I[0, 0], 0]
ident = bad = cases = 0; two = 0
while cases < 120:
    D, NM = int(rng.integers(2, 10)), int(rng.integers(4, 8)); q, r, H = rng.uniform(1.5, 8), rng.uniform(.05, .6), 10 ** rng.uniform(.7, 2.3); a = rng.uniform(.1, 1.); lam = np.r_[np.full(D, a), a * rng.uniform(.05, .7)]; q = random_rates(q, D + 1); mu0 = stage(q, 0)[0]
    V, P = steady(lam, q, r, 1 / H, NM); N = np.array([p[0] for p in P]); f = np.maximum(-np.diff(N), 0)
    if not f.sum(): continue
    cases += 1; two += f.max() > 1; W = np.r_[np.diff(V), 0.]; x = [hvals(lam[d], W[d], stage(q, d), NM, 0., 0.) for d in range(D + 1)]; cb = max(y[1] for y in x); c = cb * 10 ** rng.uniform(0, 1.5)
    h, G, rules = [y[0] for y in x], [y[2] for y in x], [y[3] for y in x]; VV = np.repeat(V[:, None], NM + 1, 1)
    z, t = totals(lam, q, r, H, NM, c, lambda d, n: N[d], rules, h, G, VV); up, down = N[0] + np.maximum(np.diff(N), 0).sum(), f.sum()
    E = max((V[d] / H - (G[d] - r * np.arange(NM + 1))).max() for d in range(D + 1)); lo, hi = min(np.nanmin(y) for y in h), max(np.nanmax(y) for y in h); ch = [b - a for a, b in zip(h, h[1:])]
    ident = max(ident, abs(z[0] - V[0] - z[1:].sum()) / (1 + abs(z[0]))); e = 1e-9
    bad += not (-E * down / mu0 - e <= z[1] <= e and sum(map(np.nanmin, ch)) - e <= z[2] <= sum(map(np.nanmax, ch)) + e and -hi - e <= z[3] <= -lo + e and -cb * up - c * down - e <= z[4] <= e and t <= (down / mu0 if f.max() > 1 else 0) + 1e-6)
print(f"proof of Theorem 3: {cases} plans that remove robots ({two} by two or more at once), identity error {ident:.1e}, {bad} violated steps")

# 12. Step 5 of the proof for arbitrary schedules with teaching at every repair, where waiting is common; 13. Proposition 6
bad = 0; most = 0.
for _ in range(300):
    D, NM = int(rng.integers(1, 7)), 6; lam = np.sort(rng.uniform(.3, 4., D + 1))[::-1]; N = rng.integers(0, NM + 1, D + 1); N[:-1] = np.maximum(N[:-1], 1); q = random_rates(2., D + 1); mu0 = stage(q, 0)[0]; down = np.maximum(-np.diff(N), 0).sum(); zero = [np.zeros((NM + 1, NM + 1))] * (D + 1)
    t = totals(lam, q, .5, 50., NM, 1., lambda d, n: N[d], [[NM] * (NM + 1)] * (D + 1), zero, np.zeros((D + 1, NM + 1)), np.zeros((D + 1, NM + 1)))[1]
    bad += t > down / mu0 + 1e-4; most = max(most, t * mu0 / max(down, 1))
print(f"time above the target: 300 schedules, {bad} above the bound, largest share of it {most:.2f}")
bad = cases = 0; worst = 0.
while cases < 60:
    D, NM = int(rng.integers(2, 12)), int(rng.integers(5, 8)); q, r, H = rng.uniform(2, 9), rng.uniform(.1, .6), 10 ** rng.uniform(.6, 2.2); a = rng.uniform(.1, .8); lam = np.r_[np.full(D, a), a * rng.uniform(.1, .7)]; k = 10 ** rng.uniform(-2.5, .3); q = random_rates(q, D + 1)
    P, rules = costly_plan(lam, q, r, H, NM, k)
    if (np.diff(P) >= 0).all(): continue
    cases += 1; V, target, h, rules, G, cb = charged(lam, q, r, H, NM, k); c = (k + cb) * rng.choice([1., 1.5, 3.])
    z, t = totals(lam, q, r, H, NM, c, lambda d, n: target[d][n], rules, h, G, V); N = np.r_[0, P]; up, down = np.maximum(np.diff(N), 0).sum(), np.maximum(-np.diff(N), 0).sum()
    E = max((V[d] / H - (G[d] - r * np.arange(NM + 1))).max() for d in range(D + 1)); bound = sum(bound_parts(h)) + cb * up + (c - k) * down + E * t
    loss = optimum(lam, q, r, H, NM, c) - z[0]; bad += not -1e-6 <= loss <= bound + 1e-9; worst = max(worst, loss / bound); bad += abs(z[0] - V[0][0] - z[1:].sum()) > 1e-8 * (1 + abs(z[0]))
print(f"Proposition 6: {cases} charged plans that remove robots, {bad} violations, largest loss/bound {worst:.2f}")

# 14. The exact solver against value iteration, with rates that change with the stage and one or two operators; 15. the choice of the unit of time
e = 0
for _ in range(12):
    S, D, NM = int(rng.integers(1, 3)), int(rng.integers(1, 4)), 4; q = random_rates(rng.uniform(1.2, 4), D + 1); r, H = rng.uniform(.1, .6), 10 ** rng.uniform(.3, .9); cp, cm = rng.uniform(0, 1, 2); lam = np.sort(rng.uniform(.1, 1.2, D + 1))[::-1]; nxt = None
    for d in range(D, -1, -1):
        mt, mq = stage(q, d); top = NM * lam[d] + S * mq; v = {(n, N): 0. for N in range(NM + 1) for n in range(N + 1)}
        for _ in range(int(60 * H * top)):
            x = {}
            for n, N in v:
                go = [(a, b) for a in range((min(n, S) if nxt else 0) + 1) for b in range(min(n, S) + 1 - a)]; up = (N - n) * lam[d]
                x[n, N] = max((N - n - r * N + (up * v[n + 1, N] if up else 0) + (a * mt * nxt[n - 1, N] if a else 0) + (b * mq * v[n - 1, N] if b else 0) + (top - up - a * mt - b * mq) * v[n, N]) / (top + 1 / H) for a, b in go)
            for N in range(NM - 1, -1, -1):
                for n in range(N + 1): x[n, N] = max(x[n, N], x[n, N + 1] - cp)
            for N in range(1, NM + 1):
                for n in range(N): x[n, N] = max(x[n, N], x[n, N - 1] - cm)
            stop = max(abs(x[k] - v[k]) for k in v) < 1e-11; v = x
            if stop: break
        nxt = v
    a, I, _ = solve_exact(lam, q, r, 1 / H, NM, cp, cm, S_ops=S); e = max(e, abs(a[I[0, 0]] - v[0, 0]) / (1 + abs(v[0, 0])))
print(f"exact solver: largest relative error {e:.1e} in 12 cases")
lam, (mt, mq) = robots("marker", 3, 2.); x = [evaluate(lam * u, (mt * u, mq * u), .5, 300 / u) for u in (1., 7.)]
print(f"unit of time: r unchanged, largest relative difference in profit {max(abs(x[0][k] - 7 * x[1][k]) / abs(x[0][k]) for k in ('best', 'plan', 'today_rule')):.1e}")

# 16. The pilot of Section 7.4 with one robot: simulation against a closed form, which agrees with paper_numbers.py to 11 digits
l, (a, b) = robots("nut", 2, 2); k, r, H, V = 10, .5, 700., 480.; z = l[0] / (l[0] + 1 / H) * b[0] / (b[0] + 1 / H)
exact = (1 / (l[0] + 1 / H) - r * H * (1 - z)) * (1 - z ** k) / (1 - z) + z ** k * V
run, fix = rng.exponential(1 / l[0], (200000, k)), rng.exponential(1 / b[0], (200000, k)); end = np.cumsum(run + fix, 1); start = end - run - fix
x = (H * (np.exp(-start / H) - np.exp(-(start + run) / H))).sum(1) - r * H * (1 - np.exp(-end[:, -1] / H)) + np.exp(-end[:, -1] / H) * V
print(f"pilot: {exact:.2f}, simulated {x.mean():.2f} +- {1.96 * x.std() / len(x) ** .5:.2f}")

# 17. Lemma S1: the four inequalities of its proof, and the concavity of the number of running robots in the fleet, with several operators
w = np.zeros(5)
for _ in range(100):
    S, A, K = int(rng.integers(1, 6)), 10 ** rng.uniform(-1, 1.3), int(rng.integers(4, 12)); mu = lambda y: A * min(y, S); top = K + A * S; J = np.zeros((K + 2, K + 2))
    for k in range(50):
        J = np.array([[(x + (x * J[x - 1, y + 1] if x else 0) + (mu(y) * J[x + 1, y - 1] if y else 0) + (top - x - mu(y)) * J[x, y]) / top if x + y <= K else np.nan for y in range(K + 2)] for x in range(K + 2)])
        for x in range(K + 1):
            for y in range(K - x):
                w[0] = max(w[0], J[x, y + 1] - J[x + 1, y])
                if x + y + 2 <= K: w[1:4] = np.maximum(w[1:4], [J[x, y] + J[x + 1, y + 1] - J[x + 1, y] - J[x, y + 1], J[x, y] + J[x, y + 2] - 2 * J[x, y + 1], J[x, y] + J[x + 2, y] - 2 * J[x + 1, y]])
    w[4] = max(w[4], np.diff([running(N, A, S) for N in range(60)], 2).max())
print("Lemma S1: largest violation of (O), (A), (B), (C) and of concavity", *(f"{v:.0e}" for v in w))

# 18. exact.c against the slow solver in model.py, for the optimum and for plans that remove robots
e, cuts = 0, 0
for _ in range(25):
    D, NM = int(rng.integers(2, 6)), 9; lam = np.sort(rng.uniform(.1, 1.2, D + 1))[::-1]; q = random_rates(rng.uniform(1.2, 4), D + 1); r, H, c, S = rng.uniform(.1, .7), 10 ** rng.uniform(.5, 3), rng.uniform(0, 3), int(rng.integers(1, 3))
    J, I, _ = solve_exact(lam, q, r, 1 / H, NM, 0., c, None, S); e = max(e, abs(J[I[0, 0]] - optimum(lam, q, r, H, NM, c, S)) / (1 + abs(J[I[0, 0]])))
    N = rng.integers(1, NM, D + 1); rules = [[int(rng.integers(0, n + 1)) for n in range(NM + 1)] for _ in range(D + 1)]; cuts += (np.diff(N) < 0).any()
    J, I, _ = solve_exact(lam, q, r, 1 / H, NM, 0., c, list(zip(N, rules))); e = max(e, abs(J[I[0, 0]] - value(lam, q, r, H, NM, c, N, rules)) / (1 + abs(J[I[0, 0]])))
print(f"exact.c: largest relative difference {e:.1e} in 25 optima and 25 plans ({cuts} that remove robots)")
