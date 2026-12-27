"""Every number and figure of the numerical section, and Tables 2 and S2. Run: python scripts/paper_numbers.py   (from 70 minutes on two fast cores to several hours; --resume reuses finished cases)
Prints the numbers and writes results/main_cases.csv and the figures in figures/ (.pdf, .png and, if pdflatex is installed, the .pgf files that the
paper uses). Needs numpy, matplotlib and gcc.
Definitions and units: see src/model.py."""
import csv, pickle, shutil, sys
from multiprocessing import Pool
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from model import *

T2, SW, RATIO, RS, HS = ("nut", "marker"), (0, 2, 5), (2, 3, 4), (.3, .5, .7), (300, 1000)
ENDS = {"nut": ((.66, .06), (.99, .31)), "marker": ((.26, .23), (.58, .42))}      # ends of the 95% intervals of the two exponents
SENS_Q = (1.25, 1.5, 2, 3, 4, 5)
QGRID = [round(x, 2) for x in np.arange(1.1, 5.01, .1)]


def stages(l, q):
    return [(l[d], *stage(q, d)) for d in range(len(l) - 1)]


SHARES, FAIL = (.15, .4), (1, .5, .25, .1, .05)      # switching time as a share of the first teaching repair; factors on the failure rate
RARE = .1


def switching(t, h):
    """Seconds of switching that are a share h of the first teaching repair."""
    return h / (1 - h) * TASKS[t][2]


def job(j):
    kind = j[0]
    if kind in ("main", "rare"):                          # lab tasks (switching in seconds) and rare failures (switching as a share); also horizons, small costs of resizing
        _, t, g, s, r, H, m = j
        l, q = robots(t, g, s) if kind == "main" else robots(t, g, switching(t, s), fail=RARE)
        if max(running(n, q[1][-1] / l[-1]) - r * n for n in range(cap(l, q, r))) <= 1e-9: return None      # robots never pay, even after learning
        x = evaluate(l, q, r, H, m, m == 1)
        if x["best"] < 1e-9: return None                  # not worth starting
        x["q"] = q[1] / q[0]; x["A"] = q[0][0] / l[0], q[0][-1] / l[-1]
        x["unpaid"] = bool(today(l, q, r)[0] == 0)        # no robot pays at the first failure rate
        N, rules = plan_of(l, q, r, H, cap(l, q, r))[2:4]
        x["time"] = learning_time(l, q, N, rules) if (np.diff(N) >= 0).all() else np.nan
        return x
    if kind == "cert":                                    # how much the closed forms prove
        _, t, g, s, r, H, f = j
        l, q = robots(t, g, s) if f == 1 else robots(t, g, switching(t, s), fail=f)
        W, N, _ = team(l, q, r, H, 1, cap(l, q, r))
        if N[0] == 0: return None
        T = today(l, q, r); o = []
        for d, (lam, mt, mq) in enumerate(stages(l, q)):
            a = (W[d] * lam, mt / lam, mq / mt, r)
            F, ok = certified(*a); z = compare_today(*a)
            assert not ok or F == N[d]; assert (not z[0] or N[d] <= T[d]) and (not z[1] or N[d] < T[d]) and (not z[2] or N[d] > T[d])
            o.append((a[0] >= a[2] - 1, ok, *z, N[d] < T[d], N[d] > T[d]))
        return np.array(o)
    if kind == "fail":                                    # rarer failures: the fleet sized for today against the plan, learning-only fleets
        _, t, g, s, r, f = j
        l, q = robots(t, g, switching(t, s), fail=f); NM = cap(l, q, r)
        N, T = team(l, q, r, 1000, 1, NM)[1], bench(l, q, r)
        go = lambda F: schedule(l, F, q, r, 1000, NM, 1e3, 0)[0]
        return 100 * (N < T)[:-1].mean(), 100 * (N > T)[:-1].mean(), 100 * (1 - go(T) / go(N)), N[0], N[-2], T[0], T[-2], q[1][0] / q[0][0]
    if kind == "sens":                                    # sensitivity table, figure S1b and the ends of the intervals
        _, t, g, r, e = j
        l, q = robots(t, g, exponents=e); NM = cap(l, q, r)
        N, T = team(l, q, r, 1000, 1, NM)[1], bench(l, q, r)
        assert N.max() > 0
        go = lambda F: schedule(l, F, q, r, 1000, NM, 10., 0)[0]
        return 100 * (N < T)[:-1].mean(), 100 * (1 - go(T) / go(N)), 100 * (N > T)[:-1].mean()
    if kind == "scale":                                   # figure S2
        _, K, m = j
        return evaluate(*robots("marker", 2, K=K), .5, 300 * K, m, False)
    if kind == "bound":
        _, K, H = j
        l, q = robots("marker", 2, K=K); NM = cap(l, q, .5)
        V, W, N, rules, cb = plan_of(l, q, .5, H, NM)
        J = optimum(l, q, .5, H, NM, cb)
        R_, T_ = bound_parts([hvals(l[d], W[d], stage(q, d), NM, 0., cb)[0] for d in range(len(l))])
        assert (np.diff(N) >= 0).all()
        return J, J - value(l, q, .5, H, NM, cb, N, rules), R_, T_, cb * N[-1]
    if kind == "price":                                   # robots bought at m times cbar, no resale value, rent 0.3
        _, t, H, m = j
        l, q = robots(t, 2); r0, NM = .3, cap(l, q, .3)
        _, _, N, rules, cb = plan_of(l, q, r0, H, NM)
        c = m * cb; r = r0 + c / H
        J = optimum(l, q, r, H, NM, c)
        _, _, N2, rules2, cb2 = plan_of(l, q, r, H, NM)
        assert c >= cb2 and (np.diff(N2) >= 0).all()
        return dict(price=c, r=r, best=J, plan=J - value(l, q, r, H, NM, c, N2, rules2), blind=J - value(l, q, r, H, NM, c, N, rules),
                    today=J - schedule(l, bench(l, q, r), q, r, H, NM, c, 0)[0], N=(N2[0], N2[-1]), Nblind=(N[0], N[-1]))
    if kind == "patient":
        _, t, g, r = j
        l, q = robots(t, g); w, N = patient(l, q, r)
        return w, N, (N < today(l, q, r)[:-1]).mean()
    if kind == "batch":                                   # training after every b teaching repairs
        _, t, g, s, r, H, b, f = j
        l, q = robots(t, g, s, b=b) if f == 1 else robots(t, g, switching(t, s), b=b, fail=f); NM = cap(l, q, r)
        _, _, N, rules, cb = plan_of(l, q, r, H, NM)
        T = bench(l, q, r); out = dict(shrinks=np.maximum(-np.diff(N), 0).sum())
        for m in (1, 30):
            J = optimum(l, q, r, H, NM, m * cb)
            P, rp = costly_plan(l, q, r, H, NM, m * cb)
            out[m] = [100 * (1 - v / J) for v in (value(l, q, r, H, NM, m * cb, N, rules), value(l, q, r, H, NM, m * cb, P, rp), schedule(l, T, q, r, H, NM, m * cb, 0)[0])]
            out["charged shrinks", m] = np.maximum(-np.diff(P), 0).sum()
        out["held"] = (P[:-1] < T[:-1]).mean()
        k = 25 * cb                                       # Proposition 6 needs c >= k + cbar_k; the path is the same as for the charge c
        out["covered"] = 30 * cb >= k + charged(l, q, r, H, NM, k)[5] and (costly_plan(l, q, r, H, NM, k)[0] == P).all()
        return out
    if kind == "pilot":                                   # measure first: m robots, k quick repairs, then k teaching repairs, then the plan with the right values
        _, t, g, s, r, f = j
        H, (l, q) = 1000, robots(t, g, s) if f == 1 else robots(t, g, switching(t, s), fail=f)
        NM = cap(l, (q[0] * 1.2, q[1] * 1.2), r) + 5
        _, _, N, rules, c = plan_of(l, q, r, H, NM)
        J = optimum(l, q, r, H, NM, c)
        if N[0] == 0 or J <= 1e-9: return None
        out = {"best": J}
        for m in (1, 2, 5, 10):
            for k in (10, 30):                            # the k quick repairs are k more stages at the first failure rate; afterwards the plan never removes more than c allows
                if m >= NM: continue
                add = lambda x, y: np.r_[np.full(k, y), x]
                V = value(add(l, l[0]), (add(q[0], q[1][0]), add(q[1], q[1][0])), r, H, NM, c, np.r_[np.full(2 * k, m), N[k:]], [[NM] * (NM + 1)] * (2 * k) + rules[k:])
                out[m, k] = 100 * (1 - V / J)
        for x, y in ((1.2, 1.2), (1.2, 1 / 1.2), (1 / 1.2, 1.2), (1 / 1.2, 1 / 1.2)):                  # both repair times wrong by 20 percent from start to end: plan and fleet sized for today
            w = q[0] * x, np.maximum(q[1] * y, 1.01 * q[0] * x); _, _, P, rp, _ = plan_of(l, w, r, H, NM)
            out["wrong", x, y] = 100 * (1 - value(l, q, r, H, NM, c, np.maximum(P, 1), rp) / J), 100 * (1 - schedule(l, bench(l, w, r), q, r, H, NM, c, 0)[0] / J)
        return out
    if kind == "critical":                                # Theorem 2 at w = (1-r)(q-1)
        _, q, r, A = j
        W, lo = (1 - r) * (q - 1) * A, int(.7 * A)
        g = [gain(N, 1 / A, q, W) - r * N for N in range(lo, int(1.15 * q * A) + 8)]
        a, b = 1, int(2 * q * A) + 10
        while a < b:
            m = (a + b + 1) // 2
            a, b = (m, b) if eta(m, q * A) >= r else (a, m - 1)
        return lo + int(np.argmax(g)), a
    if kind == "team":                                    # S operators share the fleet; checked in the exact queue
        _, t, g, S = j
        l, q = robots(t, g); NM = cap(l, q, .5) * S
        W, N, a = team(l, q, .5, 1000, S, NM); T = bench(l, q, .5, S)
        assert N.max() < NM and (np.diff(N) >= 0).all() and (np.diff(T) >= 0).all()
        c = 10.0 if S > 1 else plan_of(l, q, .5, 1000, NM)[4]
        go = lambda F, mode: schedule(l, F, q, .5, 1000, NM, c, mode, S)[0]
        plan, size_today, best = go(N, 0), go(T, 0), max(go(N, 2), go(T, 2))
        out = dict(plan_loss=100 * (1 - plan / best), today_loss=100 * (1 - size_today / best), w=W[0] * l[0], first=N[0] / S, today=T[0] / S, last=N[-2] / S, ratio=(N / T)[:-1].mean(),
                   below=(N < T)[:-1].mean(), time=(1 / a[:-1]).sum(), thm=(W * q[0] * 0 + W * l >= q[1] / q[0] - 1)[:-1].mean(), upper=100 * (1 - plan / go(N, 3)))
        if S <= 2:                                        # against the exact optimum, which may follow the queue
            out["exact"] = 100 * (1 - plan / optimum(l, q, .5, 1000, NM, c, S))
        return out


JOBS = ([("rare", t, g, s, r, H, 1.) for t in T2 for g in RATIO for s in SHARES for r in RS for H in HS] + [("main", t, g, s, r, H, 1.) for t in T2 for g in RATIO for s in SW for r in RS for H in HS] + [("main", "cable", g, s, r, H, 1.) for g in (2, 3) for s in (0, 2) for r in (.5, .7) for H in HS]
        + [("main", t, g, 0, r, H, .05) for t in T2 for g in (2, 3) for r in (.5, .7) for H in HS] + [("main", t, g, 0, .5, H, 1.) for t in T2 for g in (2, 3) for H in (3000, 10000, 100000)]
        + [("main", "marker", 2, 0, .5, 300, m) for m in (2., 10., 100.)] + [("main", t, g, 0, .5, 1000, 1.) for t in T2 for g in (1.1, 1.5, 5)]
        + [("cert", t, g, s, r, H, f) for f, Z in ((1, SW), (RARE, SHARES)) for t in T2 for g in RATIO for s in Z for r in RS for H in HS]
        + [("fail", t, g, s, .5, f) for t in T2 for g in (2, 3) for s in (0, *SHARES) for f in FAIL]
        + [("sens", t, g, r, None) for t in T2 for g in sorted(set(SENS_Q) | set(QGRID)) for r in RS] + [("sens", t, g, r, e) for t in T2 for g in (2, 3) for r in (.5, .7) for e in ENDS[t]]
        + [("scale", K, m) for K in (4, 2, 1, .5, .25) for m in (.05, .25, .5, 1.)] + [("bound", K, 300 * K) for K in (.25, 1, 4)] + [("bound", 1, H) for H in (1000, 10000, 100000)]
        + [("price", t, 1000, m) for t in T2 for m in (1, 10, 30, 100)] + [("patient", t, g, r) for t in T2 for g in (2, 3) for r in (.5, .7)]
        + [("batch", t, g, 0, r, H, b, 1) for b in (50, 100) for t in T2 for g in (2, 3) for r in (.5, .7) for H in HS] + [("batch", t, g, .15, r, H, 50, RARE) for t in T2 for g in (2, 3) for r in (.5, .7) for H in HS]
        + [("critical", q, .5, A) for q in (2, 3) for A in (30, 300, 1500)] + [("team", t, g, S) for t in T2 for g in (2, 3) for S in (1, 2, 5, 10)]
        + [("pilot", t, g, s, r, f) for f, Z in ((1, SW), (RARE, SHARES)) for t in T2 for g in RATIO for s in Z for r in RS])


def loss(x, k):
    return 100 * (1 - x[k] / x["best"])


def report(R):
    print("Example: lambda=10, mu_q=60, mu_t=30 per hour")
    for r in (.3, .5, .7, .85):
        N0 = largest(lambda N: eta(N, 6), r)
        print(f" r={r}: N0={N0}, N* for w=1, 2, 3, 5:", [largest(lambda N: (1 + w) * eta(N, 3), r) for w in (1, 2, 3, 5)], f"last column {r / eta(N0, 3) - 1:.2f}")
    print("Several operators, r=0.5: operators, N0 per operator, N* per operator for w=1, 2, 3, 5")
    for S in (1, 2, 5, 10, 20):
        print("", S, largest(lambda N: eta(N, 6, S), .5) / S, [largest(lambda N: (1 + w) * eta(N, 3, S), .5) / S for w in (1, 2, 3, 5)])
    h = [np.r_[0, -np.cumsum(fixed(N, 10 / 30, 2, 3.)[2])] * 2 for N in (5, 6)]              # lambda = 10, mu_t = 30 per hour, w = 1; one teaching repair is 2 minutes
    e = h[1][:6] - h[0]
    print("example of cbar, value of a sixth robot by number broken, in minutes of output, relative to none broken:", (e - e[0]).round(2))
    for j, x in R.items():
        if x is None: print(*j, "robots never pay"); continue
        if j[0] in ("main", "rare", "scale"):
            H = j[5] if j[0] != "scale" else 300 * j[1]; N, T = x["N"][:-1], x["T"][:-1]
            print(*j, f"| q {x['q'][0]:.2f}-{x['q'][-1]:.2f}" if "q" in x else "|", f"rate {x['best'] / H:.2f} cbar {x['cbar']:.2f} |", *[f"{k} {loss(x, k):.3f}% ({x['best'] - x[k]:.1f})" for k in ("plan", "fleet_d", "fleet_up", "today_rule", "today_teach", "never") if k in x],
                  f"| N {N[0]}-{N[-1]} N0 {T[0]}-{T[-1]} held {100 * (N < T).mean():.0f} larger {100 * (N > T).mean():.0f} w {x['w'][0]:.2f} shrinks {x['dec']} teaches at every d {x['teaches']}", f"time {x['time']:.0f} no robot pays at first: {x['unpaid']}" if "time" in x else "")
        elif j[0] == "cert": print(*j, "shares of repairs: Theorem 1 %.2f, formula %.2f, N<=N0 %.2f, N<N0 %.2f, N>N0 %.2f | computed N<N0 %.2f, N>N0 %.2f" % tuple(x.mean(0)), "| at start", x[0].astype(int).tolist())
        elif j[0] == "fail": print(*j, "held %.0f larger %.0f today loses %.2f%% | N %d-%d N0 %d-%d q %.2f" % x)
        elif j[0] == "sens" and (j[2] in SENS_Q or j[4]): print(*j, "held %.0f%%, today loses %.2f%%, larger %.0f%%" % x)
        elif j[0] == "bound": print(*j, "optimum %.1f, loss %.2f | range %.1f, changes %.1f, additions %.1f, bound %.1f" % (*x, sum(x[2:])))
        elif j[0] == "price": print(*j, f"price {x['price']:.1f} r {x['r']:.3f} best {x['best']:.0f} " + " ".join(f"{k} {100 * x[k] / x['best']:.2f}%" for k in ("plan", "blind", "today")), "N", *map(int, x["N"]), "blind", *map(int, x["Nblind"]))
        elif j[0] == "patient": print(*j, "limit of w: first %.2f, last %.2f; below N0 at %.2f; first fleet %d" % (x[0][0], x[0][-1], x[2], x[1][0]))
        elif j[0] == "batch": print(*j, f"held {x['held']:.2f}, plan removes {x['shrinks']} |", " | ".join("%d cbar: plan %.2f, charged %.2f, today %.2f" % (m, *x[m]) for m in (1, 30)), "| charged removes", x["charged shrinks", 1], x["charged shrinks", 30], "covered", x["covered"])
        elif j[0] == "pilot": print(*j, f"best {x['best']:.0f} |", " ".join(f"{k}: {v:.2f}" if np.ndim(v) == 0 else f"{k[1]:.2f} {k[2]:.2f}: {v[0]:.2f} {v[1]:.2f}" for k, v in x.items() if k != "best"))
        elif j[0] == "critical": print(*j, "best fleet %d, N0 %d, ratio %.3f" % (*x, x[0] / x[1]))
        elif j[0] == "team": print(*j, " ".join(f"{k} {v:.3f}" for k, v in x.items()))
    for k, name in (("main", "laboratory nut and marker tasks"), ("rare", "rare failures")):
        c = [x["cbar"] for j, x in R.items() if j[0] == k and x and j[1] in T2 and j[2] in RATIO and j[5] in HS and j[6] == 1]
        print(f"cbar, {name}: {min(c):.1f} to {max(c):.1f} units in {len(c)} cases")
    for t in T2:
        print("smallest q from which the fleet is held back at half of the repairs or more,", t, {r: float(min(q for q in QGRID if all(R["sens", t, p, r, None][0] >= 50 for p in QGRID if p >= q))) for r in RS})


def figures(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left", "pdf.fonttype": 42, "font.family": "serif", "mathtext.fontset": "cm"})
    name, col = {"nut": "Thread nut", "marker": "Insert marker"}, {"nut": "#1f5fa8", "marker": "#b8590a"}
    plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False})      # the .pgf files take the font of the paper
    types = (".pdf", ".png") + ((".pgf",) if shutil.which("pdflatex") else ())
    save = lambda f, n: [f.savefig(ROOT / "figures" / (n + e), dpi=200) for e in types]
    f, ax = plt.subplots(1, 2, figsize=(6.5, 2.7), constrained_layout=True)
    for a, s, ti in ((ax[0], ("main", 0), "(a) Laboratory tasks"), (ax[1], ("rare", .15), "(b) Rare failures")):
        for t in T2:
            x = R[s[0], t, 3, 2 if s[0] == "main" else s[1], .5, 1000, 1.]; d = np.arange(len(x["N"]) - 1)
            a.step(d, x["N"][:-1], where="mid", color=col[t], lw=1.8, label=name[t] + ", plan")
            a.step(d, x["T"][:-1], where="mid", color=col[t], lw=1.2, ls="--", label=name[t] + ", sized for today")
        a.set(xlabel="Teaching repairs completed", ylim=(0, 9 if s[0] == "main" else 125), title=ti)
    ax[0].set_ylabel("Robots per person"); ax[0].legend(frameon=False, loc="upper left", fontsize=7.5)
    save(f, "figure1")
    f, ax = plt.subplots(1, 2, figsize=(6.5, 2.6), constrained_layout=True)
    for H, c in ((300, "#9dbfe3"), (1000, "#4f8cc9"), (10000, "#1f5fa8")):
        ax[0].plot(R["main", "nut", 2, 0, .5, H, 1.]["w"][:-1], color=c, lw=1.6, label=f"{H:,}")
    ax[0].plot(R["patient", "nut", 2, .5][0], color="black", lw=1.1, ls="--", label="limit")
    ax[0].axhline(1, color="0.55", lw=.8); ax[0].text(206, 1.04, "$q-1$", ha="right", fontsize=8, color="0.35")
    ax[0].set(xlabel="Teaching repairs completed", ylabel="Scaled value $w_d$", ylim=(0, 2.5), title="(a) Value of a teaching repair, thread nut")
    ax[0].legend(frameon=False, title="Horizon", title_fontsize=8)
    for t, ls in (("nut", "-"), ("marker", "--")):
        ax[1].plot(QGRID, [R["sens", t, q, .5, None][0] for q in QGRID], color=col[t], ls=ls, lw=1.6, label=name[t])
    ax[1].set(xlabel="Teaching time over quick repair time, $q$", ylabel="Repairs with fewer robots\nthan sized for today (%)", ylim=(0, 104), xlim=(1, 5), title="(b) How often the fleet is held back")
    ax[1].legend(frameon=False, loc="lower right")
    save(f, "figureS1")
    f, ax = plt.subplots(figsize=(3.7, 2.7), constrained_layout=True); Ks = (.25, .5, 1, 2, 4)
    for m, c, mk, lab, dy in ((.05, "#8c1d18", "s", r"$0.05\,\bar c$", -3), (.25, "#b8590a", "^", r"$0.25\,\bar c$", -3), (.5, "#5b7f2b", "D", r"$0.5\,\bar c$", -2), (1., "#1f5fa8", "o", r"$\bar c$", -6)):
        y = [loss(R["scale", K, m], "plan") for K in Ks]
        ax.plot(Ks, y, marker=mk, ms=4.5, color=c, lw=1.4); ax.annotate(lab, (4, y[-1]), xytext=(6, dy), textcoords="offset points", fontsize=8)
    ax.plot(Ks, [100 * (1 - R["scale", K, .05]["plan"] / R["scale", K, .05]["fleet_d"]) for K in Ks], marker="s", mfc="white", ms=4.5, color="#8c1d18", lw=1.2, ls=":")
    ax.text(.21, .0019, "$0.05\\,\\bar c$, compared with fleets\nthat follow learning only", fontsize=7.5, color="#8c1d18")
    ax.set(xscale="log", yscale="log", xlabel="Slowdown of learning, $K$", ylabel="Loss of the plan (%)", xlim=(.2, 7.5), ylim=(.0015, 20))
    ax.set_xticks(Ks); ax.set_xticklabels(["1/4", "1/2", "1", "2", "4"]); ax.minorticks_off(); ax.set_yticks([.01, .1, 1, 10]); ax.set_yticklabels(["0.01", "0.1", "1", "10"])
    save(f, "figureS2")
    f, axs = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True, constrained_layout=True)
    for ax, g, ti in zip(axs, (2, 3), ("(a) Handling ratio 2", "(b) Handling ratio 3")):
        for t in T2:
            for h, ls in zip((0, *SHARES), ("-", "--", ":")):
                ax.plot([1 / f_ for f_ in FAIL], [R["fail", t, g, h, .5, f_][2] for f_ in FAIL], color=col[t], ls=ls, marker="o" if t == "nut" else "s", ms=3.5, lw=1.4, label=f"{name[t]}, {100 * h:.0f}%")
        ax.set(xscale="log", xlabel="How many times rarer failures are", title=ti, ylim=(0, 10)); ax.set_xticks([1 / f_ for f_ in FAIL]); ax.set_xticklabels([f"{1 / f_:g}" for f_ in FAIL]); ax.minorticks_off()
    axs[0].set_ylabel("Lost by sizing for today (%)"); axs[0].legend(frameon=False, fontsize=7, loc="upper left", ncol=2, title="Task, share of switching time", title_fontsize=7)
    save(f, "figure2")


if __name__ == "__main__":
    store = ROOT / "build" / "robot_numbers.pkl"
    R = pickle.load(open(store, "rb")) if store.exists() and "--resume" in sys.argv else {}
    todo = [j for j in JOBS if j not in R]
    with Pool(2) as p:
        for i, (j, x) in enumerate(zip(todo, p.imap(job, todo, chunksize=1))):
            R[j] = x
            if i % 20 == 19: pickle.dump(R, open(store, "wb"))
    R = {j: R[j] for j in JOBS}
    pickle.dump(R, open(store, "wb"))
    report(R)
    figures(R)
    with open(ROOT / "results" / "main_cases.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("setting,task,handling_ratio,switching_seconds_or_share,r,horizon,q_first,q_last,best_profit,loss_plan_pct,loss_today_pct,loss_today_always_teach_pct,loss_never_teach_pct,held_back_pct,larger_pct,plan_first,plan_last,today_first,today_last,learning_time".split(","))
        for j, x in R.items():
            if j[0] in ("main", "rare") and j[6] == 1:
                N, T = (x["N"][:-1], x["T"][:-1]) if x else (None, None)
                w.writerow(["lab" if j[0] == "main" else "rare failures", *j[1:6], *([round(float(v), 4) for v in (x["q"][0], x["q"][-1], x["best"], *(loss(x, k) for k in ("plan", "today_rule", "today_teach", "never")), 100 * (N < T).mean(), 100 * (N > T).mean(), N[0], N[-1], T[0], T[-1], x["time"])] if x else ["robots never pay"])])
