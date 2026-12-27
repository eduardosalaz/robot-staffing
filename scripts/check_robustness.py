"""Checks src/phase.c against a simulation of a small example (about a minute). Run: python scripts/check_robustness.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from robustness import SHAPES, phase

rng = np.random.default_rng(5)
LAM, MT, MQ = np.array([.6, .4, .25]), np.array([1., 1.1, 1.2]), np.array([2., 2.3, 2.6])
R, H, N, THR, NM = .3, 15, [3, 4, 5], [2, 3, 5], 6


def repair(mu, cv2):
    k, cv = SHAPES[cv2]
    if k: return rng.gamma(k, 1 / (k * mu))
    p = .5 * (1 + np.sqrt((cv - 1) / (cv + 1))); w = p if rng.random() < p else 1 - p
    return rng.exponential(1 / (2 * w * mu))


def simulate(cv2):
    t, d, n, g = 0., 0, 0, 0.
    while t < 25 * H:
        if n == 0:
            e = t + rng.exponential(1 / (N[d] * LAM[d])); g += (1 - R) * N[d] * H * (np.exp(-t / H) - np.exp(-e / H)); t, n = e, 1; continue
        teach = n <= THR[d] and d < len(LAM) - 1; end = t + repair((MT if teach else MQ)[d], cv2)
        while t < end:
            s = rng.exponential(1 / ((N[d] - n) * LAM[d])) if n < N[d] else np.inf; e = min(t + s, end)
            g += (N[d] - n - R * N[d]) * H * (np.exp(-t / H) - np.exp(-e / H)); n += t + s < end; t = e
        n -= 1; d += teach
    return g


bad = 0
for cv2 in SHAPES:
    x = np.array([simulate(cv2) for _ in range(12000)]); se = x.std() / len(x) ** .5
    f = lambda mode, *a: phase(LAM, (MT, MQ), R, H, NM, 1., cv2, mode, *a)[0]
    v, rule, best = f(0, N, [[m] * (NM + 1) for m in THR]), f(1, N), f(2)
    z = (x.mean() - v) / se; ok = abs(z) < 4 and v <= rule + 1e-9 <= best + 2e-9; bad += not ok
    print(f"CV2 {cv2}: solver {v:.4f}, simulation {x.mean():.4f} (standard error {se:.4f}, z {z:+.1f}), ordering of the three modes {'ok' if ok else 'WRONG'}")
sys.exit(bad)
