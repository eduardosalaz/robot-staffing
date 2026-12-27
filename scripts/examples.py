"""Numbers of the paper that need no exact solver: Table S1, the examples of Section 5, the running and operating times of Section 7.1 and the
resizing threshold with training in rounds (Section S6). Run: python scripts/examples.py   (about three minutes). Needs numpy and gcc."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from model import *
from paper_numbers import HS, RARE, SHARES, T2, switching

print("Table S1, q = 2: N, A_t, never teach up to w, always teach from w")
for N, A in ((3, 3), (6, 3), (10, 5), (20, 10)):
    print(f"  {N:2d} {A:2d}  %.3f  %.3f" % limits(N, A, 2))

print("Section 5.1, two peaks: q = 5, A_t = 5, w = 1.9, r = 0.55")
print("  G_N - rN:", ", ".join(f"{fixed(N, 1 / 5, 5, 1.9 * 5)[0] - .55 * N:.3f} at N = {N}" for N in (13, 14, 15)))

print("Section 5.2, large fleets: r = 0.5, w = 1, repairs of Table 2 (60 and 30 per hour)")
for lam in (1, .05):
    best, today_ = largest(lambda N: 2 * eta(N, 30 / lam), .5), largest(lambda N: eta(N, 60 / lam), .5)
    print(f"  lambda = {lam}: N* = {best}, N0 = {today_}, ratio {best / today_:.2f}")

print("Section 7.1, rare failures: running time before a failure, in teaching repairs of the same stage, and at first if a teaching repair takes 2.5 minutes")
for t in T2:
    for h in SHARES:
        l, (mt, _) = robots(t, 2, switching(t, h), fail=RARE)
        print(f"  {t}, switching {100 * h:.0f}%: {mt[0] / l[0]:.1f} at first, {mt[-1] / l[-1]:.1f} after learning; {2.5 / l[0]:.1f} minutes at first")
print("  horizons of 300 and 1,000 in hours:", ", ".join(f"{H * 2.5 / 60:.1f}" for H in HS))

x = []
for t in T2:
    for g in (2, 3):
        for r in (.5, .7):
            for H in HS:
                l, q = robots(t, g, switching(t, .15), fail=RARE, b=50)
                x.append(plan_of(l, q, r, H, cap(l, q, r))[4])
print(f"Section S6, cbar in the {len(x)} cases of Table S6: {min(x):.1f} to {max(x):.1f} units")
