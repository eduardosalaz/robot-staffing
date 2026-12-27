"""Fits the learning curves of Table 3 from mulligan_episodes.csv: the exponents with which takeovers per hour and seconds per correction fall with the
number of training episodes, 95% intervals from resampling episodes, and the levels at 100 episodes used in src/model.py. Needs numpy. Run: python data/mulligan_fit.py"""
import collections, csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def slope(T, what):
    """Exponent by Poisson regression (rate: takeovers on running time) or by weighted regression of logarithms (length)."""
    x, run, corr, n = T.T; z = np.log(x / 100)
    if what == "length":
        y = np.log(corr / n); m = np.average(z, weights=n)
        return -np.sum(n * (z - m) * (y - np.average(y, weights=n))) / np.sum(n * (z - m) ** 2)
    b = 0.0
    for _ in range(50):
        p = run * np.exp(-b * z); p = p / p.sum(); m = p @ z
        step = (n @ z / n.sum() - m) / (p @ z ** 2 - m ** 2); b -= step
        if abs(step) < 1e-12: break
    return b


if __name__ == "__main__":
    data, rng = collections.defaultdict(list), np.random.default_rng(0)
    for r in csv.DictReader(open(HERE / "mulligan_episodes.csv")):
        data[r["task"]].append([float(r[k]) for k in ("training_episodes", "running_s", "correcting_s", "takeovers")])
    for task, v in data.items():
        v = np.array(v); groups = [v[v[:, 0] == x] for x in np.unique(v[:, 0])]
        total = lambda gs: np.array([np.r_[g[0, 0], g[:, 1:].sum(0)] for g in gs])
        T = total(groups); e = [slope(T, w) for w in ("rate", "length")]
        B = [[slope(R, w) for w in ("rate", "length")] for R in (total([g[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(1000))]
        z, n = np.log(T[:, 0] / 100), T[:, 3]
        level = 3600 * n.sum() / (T[:, 1] @ np.exp(-e[0] * z)), np.exp(np.average(np.log(T[:, 2] / n) + e[1] * z, weights=n))
        ci = np.percentile(B, [2.5, 97.5], axis=0).T
        print(f"{task}: takeovers {level[0]:.1f} per hour, exponent {e[0]:.3f} ({ci[0][0]:.2f} to {ci[0][1]:.2f}); correction {level[1]:.2f} s, exponent {e[1]:.3f} ({ci[1][0]:.2f} to {ci[1][1]:.2f}); repairs per episode {n.sum() / len(v):.2f}")
