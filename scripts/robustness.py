"""Repair times that are not exponential (robustness test). Run: python scripts/robustness.py   (about a quarter of an hour on two cores)
The plan is computed as in the paper, for exponential repair times with the same means, and then evaluated when the repair times have another
squared coefficient of variation (CV2). Benchmark: the best policy that changes the fleet when robots learn. Writes results/robustness.csv."""
import csv, subprocess, sys
from multiprocessing import Pool
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from model import *
from model import compiled
from paper_numbers import HS, RATIO, RARE, RS, SHARES, SW, T2, switching

PHASE = compiled("phase")
SHAPES = {1.0: (1, 1.0), 0.5: (2, 1.0), 0.25: (4, 1.0), 0.0625: (16, 1.0), 2.0: (0, 2.0)}      # CV2: Erlang phases, or 0 for a mixture of two exponentials


def phase(lam, q, r, H, NM, c, cv2, mode, N=None, rules=None):
    line = lambda v, f=float: " ".join(repr(f(x)) for x in v) + "\n"
    k, cv = SHAPES[cv2]
    s = f"{len(lam) - 1} {float(r)!r} {1 / H!r} {NM} {float(c)!r} {k} {cv!r} {mode}\n" + line(lam) + line(rates(q, len(lam))[0]) + line(rates(q, len(lam))[1])
    if mode < 2: s += line(N, int)
    if mode == 0: s += "".join(line(m, int) for m in rules)
    o = subprocess.run([PHASE], input=s, capture_output=True, text=True, check=True).stdout.split()
    return float(o[0]), int(o[1]), int(o[2])


def job(j):
    kind, t, g, s, r, H = j
    l, q = robots(t, g, s) if kind == "lab" else robots(t, g, switching(t, s), fail=RARE)
    NM = cap(l, q, r) + 5
    if max(running(n, q[1][-1] / l[-1]) - r * n for n in range(NM)) <= 1e-9: return None
    _, _, N, rules, cb = plan_of(l, q, r, H, NM)
    if N[0] == 0 or (np.diff(N) < 0).any(): return None
    T = np.maximum.accumulate(bench(l, q, r)); out = []
    for cv2 in SHAPES:
        best, first, hit = phase(l, q, r, H, NM, cb, cv2, 2)
        assert not hit
        if best <= 1e-9: return None
        plan = phase(l, q, r, H, NM, cb, cv2, 0, N, rules)[0]; size_today = phase(l, q, r, H, NM, cb, cv2, 1, T)[0]
        out.append((*j, cv2, best, 100 * (1 - plan / best), 100 * (1 - size_today / best), N[0], T[0], first))
    return out


JOBS = [("rare failures", t, g, s, r, H) for t in T2 for g in RATIO for s in SHARES for r in RS for H in HS] + [("lab", t, g, s, r, H) for t in T2 for g in RATIO for s in SW for r in RS for H in HS]

if __name__ == "__main__":
    with Pool(2) as p: R = [x for y in p.imap(job, JOBS) if y for x in y]
    with open(ROOT / "results" / "robustness.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("setting,task,handling_ratio,switching,r,horizon,cv2,best_profit,loss_plan_pct,loss_today_pct,plan_first,today_first,best_first".split(","))
        w.writerows([[f"{v:.4f}" if isinstance(v, float) and i > 6 else v for i, v in enumerate(x)] for x in R])
    for kind in ("rare failures", "lab"):
        for cv2 in sorted(SHAPES):
            for H in HS:
                x = np.array([y[8:13] for y in R if y[0] == kind and y[6] == cv2 and y[5] == H], float)
                print(f"{kind}, CV2 {cv2}, horizon {H}: {len(x)} cases, plan loses {x[:, 0].min():.2f}-{x[:, 0].max():.2f}%, today {x[:, 1].min():.2f}-{x[:, 1].max():.2f}% (median {np.median(x[:, 1]):.2f}), best first fleet below N0 in {(x[:, 4] < x[:, 3]).mean():.0%}, plan better in {(x[:, 0] < x[:, 1]).mean():.0%}")
