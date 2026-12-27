"""Model, plan, exact solver and benchmarks for "Staffing a Repair Queue That Learns". Needs numpy, gcc, schedule.c, team.c and exact.c.
Units: money in the output of one running robot per unit of time. r is the full cost of a robot: rent plus delta times the cost of adding it.
c is the cost of adding and later removing a robot.
Repair rates: the argument q is either a number (then mu_t = 1 and mu_q = q at every stage) or a pair (mu_t, mu_q) of arrays over the stages d."""
import os, subprocess
from pathlib import Path
HERE = Path(__file__).resolve().parent
import numpy as np

BUILD = HERE.parent / "build"


def compiled(name):
    """Path of the compiled C program. Compiles src/NAME.c into build/ if it is missing or older than its source."""
    src, exe = HERE / f"{name}.c", BUILD / name
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        BUILD.mkdir(exist_ok=True)
        tmp = BUILD / f"{name}.{os.getpid()}.tmp"      # renamed when ready, so that runs in parallel never meet a half-written file
        subprocess.run(["gcc", "-O3", "-march=native", "-w", "-o", str(tmp), str(src), "-lm"], check=True)
        os.replace(tmp, exe)
    return str(exe)


EXE, TEAM, EXACT = compiled("schedule"), compiled("team"), compiled("exact")


def rates(q, n):
    """(mu_t, mu_q) for n stages."""
    return (np.ones(n), np.full(n, float(q))) if np.isscalar(q) else (np.asarray(q[0], float), np.asarray(q[1], float))


def stage(q, d):
    """The repair rates of stage d, as a pair."""
    return (1.0, float(q)) if np.isscalar(q) else (float(q[0][d]), float(q[1][d]))


def fixed(N, lam, q, W):
    """Best repair rule for N robots at one stage: average reward G_N, threshold m, losses Delta_1..Delta_N (stable partial sums).
    Here q is a number or a pair (mu_t, mu_q) of numbers, and W the value of a teaching repair."""
    mt, mq = (1.0, q) if np.isscalar(q) else q
    best = None
    for m in range(N + 1):
        up = (N - np.arange(N)) * lam; dn = np.where(np.arange(1, N + 1) <= m, mt, mq)
        p = np.r_[0, np.cumsum(np.log(up / dn))]; p = np.exp(p - p.max()); p /= p.sum()
        f = N - np.arange(N + 1.0); f[1:m + 1] += W * mt; g = p @ f
        if best is None or g > best[0] + 1e-12 * (1 + abs(g)): best = (g, m, p, f, up)
    g, m, p, f, up = best; e = (f - g) * p; lo = np.cumsum(e)[:-1]; hi = -(np.cumsum(e[::-1])[::-1][1:])
    return g, m, np.where(np.cumsum(p)[:-1] < .5, lo, hi) / (up * np.maximum(p[:-1], 1e-300))


def steady(lam, q, r, de, NM):
    """Recursion (2): V(d) and the pairs (N_d, threshold)."""
    W, N, _, V = team_all(lam, q, r, 1 / de, 1, NM)
    return V, [(int(N[d]), fixed(int(N[d]), lam[d], stage(q, d), max(W[d], 0))[1] if N[d] else 0) for d in range(len(lam))]


def hvals(lam, W, q, NM, cp, cm):
    """Relative values h_N(n) at one stage, shifted so that the largest value of h_{N+1}-h_N is cp. Returns h, the largest range of these differences, gains, thresholds."""
    h = np.full((NM + 1, NM + 1), np.nan); h[0, 0] = 0; G = [0.0]; M = [0]; s = 0
    for N in range(1, NM + 1):
        g, m, D = fixed(N, lam, q, W); x = np.r_[0, -np.cumsum(D)]; u = x[:N] - h[N - 1, :N]; s = max(s, u.max() - u.min())
        h[N, :N + 1] = x + (cp - u.max()); G.append(g); M.append(m)
    return h, s, np.array(G), M


def index(NM):
    S=[(n,N) for N in range(NM+1) for n in range(N+1)];return S,{x:i for i,x in enumerate(S)}
def solve_exact(lam,q,r,de,NM,cp,cm,plan=None,S_ops=1):
    """Slow version of exact.c, kept as a check. Best value over all policies that may resize at any moment (adding costs cp, removing a running robot cm).
    With plan=[(N_d)], the value of the plan: move to N_d as soon as possible, best fixed-fleet rule from the steady-state values."""
    S,I=index(NM);k=len(S);n=np.array([x[0] for x in S]);N=np.array([x[1] for x in S]);R=(N-n)-r*N
    upN=np.array([I.get((a,b+1),-1) for a,b in S]);dnN=np.array([I.get((a,b-1),-1) for a,b in S]);f=np.array([I.get((a+1,b),-1) for a,b in S]);b_=np.array([I.get((a-1,b),-1) for a,b in S])
    nx=None;act=np.where(n>0,1,0);out=[];idx=np.arange(k);MT,MQ=rates(q,len(lam));ops=np.minimum(n,S_ops)
    for d in range(len(lam)-1,-1,-1):
        fr=(N-n)*lam[d];mt=ops*MT[d];mq=ops*MQ[d]
        if plan is not None:
            T,rule=plan[d];act=np.where(N<T,3,np.where((N>T)&(n<N),4,np.where(n==0,0,np.where(n<=np.array(rule)[N],2 if nx is not None else 1,1))))
        for it in range(200):
            A=np.zeros((k,k));rhs=np.zeros(k);c=act<=2
            rt=np.where(act==1,mq,np.where(act==2,mt,0.))
            A[idx[c],idx[c]]=de+fr[c]+rt[c];z=c&(f>=0);A[idx[z],f[z]]-=fr[z];z=act==1;A[idx[z],b_[z]]-=mq[z];rhs[c]=R[c]
            z=act==2
            if z.any():rhs[z]+=mt[z]*nx[b_[z]]
            z=act==3;A[idx[z],idx[z]]=1;A[idx[z],upN[z]]=-1;rhs[z]=-cp;z=act==4;A[idx[z],idx[z]]=1;A[idx[z],dnN[z]]=-1;rhs[z]=-cm
            v=np.linalg.solve(A,rhs)
            if plan is not None:break
            base=R+fr*np.where(f>=0,v[f]-v,0)-de*v
            best=np.zeros(k);na=act.copy();tol=1e-9*(1+abs(v).max()*de)+1e-10
            q1=np.where(n>0,base+mq*(v[b_]-v),base);q2=np.where(n>0,base+mt*(nx[b_]-v),-1e300) if nx is not None else np.full(k,-1e300)
            cur=np.where(act==1,q1,np.where(act==2,q2,np.where(act==0,base,0)))
            # continuous actions compared by drift, jumps by value
            g3=np.where(upN>=0,v[upN]-cp-v,-1e300);g4=np.where((dnN>=0)&(n<N),v[dnN]-cm-v,-1e300);cont=np.maximum(np.maximum(q1,q2),base)
            imp=cont>tol;na[imp&(q1>=q2)&(n>0)]=1;na[imp&(q2>q1)&(n>0)]=2;na[imp&(n==0)]=0
            j=np.maximum(g3,g4);z=(j>1e-9*(1+abs(v)))&(j>cont*0);na[z]=np.where(g3>=g4,3,4)[z]
            if (na==act).all():
                t=1e-7*(1+abs(v).max()*de);assert cont.max()<=t and g3.max()<=1e-7*(1+abs(v).max()) and g4.max()<=1e-7*(1+abs(v).max())   # optimality conditions
                break
            act=na
        nx=v;out.append(v)
    return out[-1],I,S


def eta(N, A, S=1):
    """Output added by robot N with S operators, each repairing at rate A times the failure rate."""
    return running(N, A, S) - running(N - 1, A, S)


def running(N, A, S=1):
    """Average number of running robots."""
    if N == 0:
        return 0.0
    n = np.arange(N)
    p = np.r_[0, np.cumsum(np.log((N - n) / (A * np.minimum(n + 1, S))))]
    p = np.exp(p - p.max())
    return float((N - np.arange(N + 1)) @ p / p.sum())


def largest(f, r):
    N = 0
    while f(N + 1) >= r:
        N += 1
    return N


def schedule(lam, N, q, r, H, NM, c, mode, S=1):
    """Exact value of a fleet that depends on d only. mode 0: best repair rule; 1: always teach; 2: also improve the fleet;
    3: upper bound on the value of every such fleet."""
    s = f"{len(lam) - 1} {float(r)!r} {1 / H!r} {NM} 0 {float(c)!r} {mode} {S}\n" + "".join(" ".join(repr(float(x)) for x in v) + "\n" for v in (lam, *rates(q, len(lam)))) + " ".join(str(int(x)) for x in N) + "\n"
    o = subprocess.run([EXE], input=s, capture_output=True, text=True, check=True).stdout
    assert "#" not in o
    o = o.split()
    return float(o[0]), np.array(o[1:], int)


def cap(lam, q, r):
    return largest(lambda N: eta(N, stage(q, -1)[1] / lam[-1]), r) + 7      # the largest fleet allowed; a larger limit changes no result


def bench(lam, q, r, S=1):
    """The fleet sized for today as a benchmark: N_0, but at least one robot."""
    return np.maximum(today(lam, q, r, S), 1)


def today(lam, q, r, S=1):
    """N_0 at every stage."""
    return np.array([largest(lambda n: eta(n, stage(q, d)[1] / lam[d], S), r) for d in range(len(lam))])


def plan_of(lam, q, r, H, NM):
    V, P = steady(lam, q, r, 1 / H, NM)
    W = np.r_[np.diff(V), 0.0]
    N = np.array([p[0] for p in P])
    assert N.max() < NM
    rules = [hvals(lam[d], max(W[d], 0), stage(q, d), NM, 0, 0) for d in range(len(lam))]
    return V, W, N, [h[3] for h in rules], max(h[1] for h in rules)


def exact(lam, q, r, H, NM, c, S=1, plan=None):
    """Best profit over all policies, or the profit of a plan (fleets by stage, repair thresholds by stage and fleet)."""
    line = lambda v, f=float: " ".join(repr(f(x)) for x in v) + "\n"
    s = f"{len(lam) - 1} {float(r)!r} {1 / H!r} {NM} {float(c)!r} {S} {int(plan is not None)}\n" + line(lam) + line(rates(q, len(lam))[0]) + line(rates(q, len(lam))[1])
    if plan: s += line(plan[0], int) + "".join(line(m, int) for m in plan[1])
    return float(subprocess.run([EXACT], input=s, capture_output=True, text=True, check=True).stdout.split()[0])


def value(lam, q, r, H, NM, c, N, rules):
    return exact(lam, q, r, H, NM, c, 1, (N, rules))


def optimum(lam, q, r, H, NM, c, S=1):
    return exact(lam, q, r, H, NM, c, S)


def evaluate(lam, q, r, H, mult=1.0, full=True):
    D, NM = len(lam) - 1, cap(lam, q, r)
    V, W, N, rules, cbar = plan_of(lam, q, r, H, NM)
    c = mult * cbar
    T = bench(lam, q, r)
    x = dict(cbar=cbar, N=N, T=T, W=W, w=W * lam, dec=np.maximum(-np.diff(N), 0).sum(), teaches=all(rules[d][N[d]] >= 1 for d in range(D)))
    x["best"] = optimum(lam, q, r, H, NM, c)
    x["plan"] = value(lam, q, r, H, NM, c, N, rules)
    x["fleet_d"], x["Nd"] = max((schedule(lam, s, q, r, H, NM, c, 2) for s in (N, T)), key=lambda z: z[0])
    x["fleet_up"] = schedule(lam, N, q, r, H, NM, c, 3)[0]             # no learning-only fleet can earn more
    if full:
        x["today_rule"] = schedule(lam, T, q, r, H, NM, c, 0)[0]       # today's fleet, best repair rule for it
        x["today_teach"] = schedule(lam, T, q, r, H, NM, c, 1)[0]      # today's fleet, always teaching
        x["today_plan"] = value(lam, q, r, H, NM, c, T, rules)         # today's fleet, the plan's repair rule
        x["never"] = max(value(lam, q, r, H, NM, c, [n] * (D + 1), [[0] * (NM + 1)] * (D + 1)) for n in range(0, T[0] + 3))
    e = 1e-6 * abs(x["best"]) + 1e-9
    assert x["best"] >= x["fleet_up"] - e and x["fleet_up"] >= x["fleet_d"] - e and x["fleet_d"] >= x["plan"] - e
    return x


def erlang(N, A):
    b = 1.0
    for k in range(1, N + 1):
        b = A * b / (k + A * b)
    return b


def limits(N, A, q):
    """Never teach is optimal up to the first value of w, always teaching from the second. A = mu_t / lambda."""
    bt, bq = erlang(N, A), erlang(N, q * A)
    return (q - 1) * (1 - q * A * (1 - bq) / N), (q - 1) * (1 - bt) / (1 + (q - 1) * bt)


def certified(w, A, q, r):
    """The fleet given by the formula of Theorem 1, and whether Proposition 3 proves it optimal."""
    F = largest(lambda N: (1 + w) * eta(N, A), r)
    if F == 0 or w < limits(F, A, q)[1]:
        return F, False
    v, N, top = (1 + w) * running(F, A) - r * F, F + 1, max(q, 1 + w) * A
    while top - r * N > v:
        lo, hi = limits(N, A, q)
        s = min(max((w - lo) / (hi - lo), 0), 1)
        U = (1 + w) * running(N, A) if w >= hi else (1 - s) * running(N, q * A) + s * (1 + hi) * running(N, A)
        if U - r * N > v + 1e-12:
            return F, False
        N += 1
    return F, True


def patient(lam, q, r):
    """Limits of w_d and of the plan's fleet as the horizon tends to infinity (Proposition 4)."""
    NM = cap(lam, q, r)
    best = lambda d, W: max((fixed(n, lam[d], stage(q, d), W)[0] - r * n, n) for n in range(1, NM + 1))
    goal = max(running(n, stage(q, -1)[1] / lam[-1]) - r * n for n in range(NM + 1))
    w, fleet = [], []
    for d, l in enumerate(lam[:-1]):
        lo, hi = 0.0, 1.0
        while best(d, hi)[0] < goal:
            hi *= 2
        for _ in range(45):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if best(d, m)[0] < goal else (lo, m)
        w.append(hi * l)
        fleet.append(best(d, hi)[1])
    return np.array(w), np.array(fleet)


def learning_time(lam, q, N, rules):
    """Expected time until the last teaching repair under the plan in the exact model (fleets that never shrink), in teaching repairs."""
    t = np.zeros(N[-1] + 1)
    for d in range(len(lam) - 2, -1, -1):
        n, m = N[d], rules[d][N[d]]
        mt, mq = stage(q, d)
        if m == 0:
            return np.inf
        A, b = np.zeros((n + 1, n + 1)), np.ones(n + 1)
        for k in range(n + 1):
            up = (n - k) * lam[d]
            A[k, k] = up + (0 if k == 0 else mt if k <= m else mq)
            if up: A[k, k + 1] = -up
            if k > m: A[k, k - 1] = -mq
            elif k: b[k] += mt * t[k - 1]
        t = np.linalg.solve(A, b)
    return t[0]


def team_all(lam, q, r, H, S, NM):
    """Recursion (2) for S operators: lists of W_d, the best fleet, the rate of teaching repairs, and V(d)."""
    s = f"{len(lam) - 1} {float(r)!r} {1 / H!r} {S} {NM}\n" + "".join(" ".join(repr(float(x)) for x in v) + "\n" for v in (lam, *rates(q, len(lam))))
    o = np.array([x.split() for x in subprocess.run([TEAM], input=s, capture_output=True, text=True, check=True).stdout.splitlines()], float)
    return o[:, 0], o[:, 1].astype(int), o[:, 2], o[:, 3]


def team(lam, q, r, H, S, NM):
    return team_all(lam, q, r, H, S, NM)[:3]


def costly_plan(lam, q, r, H, NM, c):
    """The steady-state plan that charges c for each robot it removes (Section 6.3); the fleet is then part of the state.
    Returns the fleets on its path from no robots, and the repair thresholds by learning stage and fleet."""
    D, up, path, rules = len(lam) - 1, None, [], []
    best = np.zeros((D + 1, NM + 1), int)
    move = c * np.maximum(np.subtract.outer(np.arange(NM + 1), np.arange(NM + 1)), 0)
    for d in range(D, -1, -1):
        U, M = np.zeros(NM + 1), [0] * (NM + 1)
        mt, mq = stage(q, d)
        for N in range(1, NM + 1):
            k = np.arange(N + 1)
            L = np.r_[0, np.cumsum(np.log((N - k[:-1]) * lam[d] / mt))]
            m = k[:, None] if up is not None else k[:1, None]
            p = L - np.maximum(k - m, 0) * np.log(mq / mt)
            p = np.exp(p - p.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            a = mt * (p * ((k >= 1) & (k <= m))).sum(1)
            v = (p @ (N - k) - r * N + (a * up[N] if up is not None else 0)) / (1 / H + a)
            M[N] = int(v.argmax()); U[N] = v.max()
        val = U[None, :] - move
        best[d] = val.argmax(1); up = val.max(1); rules.append(M)
    N = 0
    for d in range(D + 1):
        N = best[d][N]; path.append(N)
    return np.array(path), rules[::-1]


def batches(x, b):
    """The same learning curve when the robots' policy is updated only after every b teaching repairs."""
    return x[np.arange(len(x)) // b * b]


def charged(lam, q, r, H, NM, k):
    """All quantities of Proposition 6 for the removal charge k: V[d][N], the target fleet, relative values h[d][N][n], thresholds, gains, cbar."""
    D = len(lam) - 1
    V, target = np.zeros((D + 1, NM + 1)), np.zeros((D + 1, NM + 1), int)
    move = k * np.maximum(np.subtract.outer(np.arange(NM + 1), np.arange(NM + 1)), 0)
    for d in range(D, -1, -1):
        U = np.zeros(NM + 1); mt, mq = stage(q, d)
        for N in range(1, NM + 1):
            j = np.arange(N + 1); L = np.r_[0, np.cumsum(np.log((N - j[:-1]) * lam[d] / mt))]; m = j[:, None] if d < D else j[:1, None]
            p = L - np.maximum(j - m, 0) * np.log(mq / mt); p = np.exp(p - p.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); a = mt * (p * ((j >= 1) & (j <= m))).sum(1)
            U[N] = ((p @ (N - j) - r * N + (a * V[d + 1][N] if d < D else 0)) / (1 / H + a)).max()
        x = U[None, :] - move; V[d] = x.max(1)
        for N in range(NM + 1):
            c = np.flatnonzero(x[N] >= V[d][N] - 1e-12 * (1 + abs(V[d][N]))); target[d][N] = c[np.argmin(abs(c - N))]
    h, rules, gains, cbar = [], [], [], 0.0
    for d in range(D + 1):
        z = np.full((NM + 1, NM + 1), np.nan); z[0, 0] = 0; g, m = [0.0], [0]
        for N in range(1, NM + 1):
            W = V[d + 1][N] - V[d][N] if d < D else 0.0
            assert W >= -1e-9 * (1 + abs(V[d][N]))
            a, b, loss = fixed(N, lam[d], stage(q, d), max(W, 0)); y = np.r_[0, -np.cumsum(loss)]; u = y[:N] - z[N - 1, :N]
            cbar = max(cbar, u.max() - u.min()); z[N, :N + 1] = y - u.max(); g.append(a); m.append(b)
        h.append(z); rules.append(m); gains.append(np.array(g))
    return V, target, h, rules, gains, cbar


def bound_parts(h):
    """The first two terms of the bound in Theorem 3: the range of the relative values and the sum of the ranges of their changes."""
    R = max(np.nanmax(x) for x in h) - min(np.nanmin(x) for x in h)
    return R, sum(np.nanmax(b - a) - np.nanmin(b - a) for a, b in zip(h, h[1:]))


# Measured learning curves (mulligan_fit.py): takeovers per hour of running and seconds per correction after 100 episodes, the exponents with
# which they fall, teaching repairs per episode, and the last number of episodes.
TASKS = {"nut": (550.3, .817, 3.28, .188, 1.04, 300), "marker": (323.1, .424, 3.87, .328, 1.0, 300), "cable": (584.4, .245, 4.97, 0., 2.12, 500)}


def robots(task, ratio, s=0.0, K=1, fail=1.0, b=1, exponents=None):
    """Failure and repair rates by learning stage. ratio: handling time of a teaching repair over that of a quick one. s: seconds to notice a failure
    and switch, added to every repair. K: learning K times slower. fail: scales the failure rate. b: training after every b teaching repairs.
    The unit of time is the mean teaching repair at the first stage, so mu_t starts at 1. Returns lam, (mu_t, mu_q)."""
    rate, e_rate, sec, e_sec, k, last = TASKS[task]
    if exponents: e_rate, e_sec = exponents
    x = 1 + np.arange(int(k * (last - 100) * K) + 1) / (100 * k * K)
    if b > 1: x = batches(x, b)
    unit, tau = s + sec, sec * x ** -e_sec
    return fail * rate / 3600 * x ** -e_rate * unit, (unit / (s + tau), unit / (s + tau / ratio))


def compare_today(w, A, q, r):
    """Proposition 3(ii) to (iv), closed forms only: every best fleet is (at most, below, above) N_0."""
    quick, teach = (lambda N: running(N, q * A)), (lambda N: (1 + w) * running(N, A))
    N0 = largest(lambda n: eta(n, q * A), r)
    top = int(max(q, 1 + w) * A / r) + 2                       # larger fleets cannot even earn their cost
    low = np.array([max(quick(n), teach(n)) - r * n for n in range(top + 1)])
    up = [0.0]
    for N in range(1, top + 1):
        lo, hi = limits(N, A, q)
        z = min(max((w - lo) / (hi - lo), 0), 1) if hi - lo > 1e-12 else float(w >= hi)
        up.append((teach(N) if w >= hi else (1 - z) * quick(N) + z * (1 + hi) * running(N, A)) - r * N)
    up = np.array(up); e = 1e-10
    return bool(up[N0 + 1:].max() < low[:N0 + 1].max() - e), bool(N0 >= 1 and up[N0:].max() < low[:N0].max() - e), bool(up[:N0 + 1].max() < low[N0 + 1:].max() - e)


def gain(N, lam, q, W):
    """G_N by evaluating all thresholds at once, for large fleets (mu_t = 1)."""
    k = np.arange(N + 1); L = np.r_[0, np.cumsum(np.log((N - k[:-1]) * lam))]; Q = L - k * np.log(q)
    lg = lambda v: np.log(np.maximum(v, 1e-300)); head = np.logaddexp.accumulate; tail = lambda v: np.r_[np.logaddexp.accumulate(v[::-1])[::-1][1:], -1e300] + k * np.log(q)
    return np.exp(np.logaddexp(head(L + lg(N - k + W * (k > 0))), tail(Q + lg(N - k))) - np.logaddexp(head(L), tail(Q))).max()
