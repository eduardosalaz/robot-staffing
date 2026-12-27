"""Evidence on the handling ratio (Section S4) from the recordings behind the learning curves (Mulligan, MIT license), on the same three tasks.

1. For every correction in which the arm visibly goes back, how long that takes and how long the whole correction lasts. The arm has gone back when it is
   within a tolerance of a position that it had some distance of movement before the takeover, with a similar gripper opening.
2. After the operator hands control back, how often a new takeover follows within 10 seconds, for the shortest third of the corrections of a round
   and for the others.
Run: python data/mulligan_ratio.py DATA_FOLDER   (the folder of mulligan_curves.py; downloads about 0.4 GB if empty). Needs numpy, pandas, pyarrow.
Writes mulligan_ratio.csv, one row per correction."""
import csv, sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
from mulligan_curves import ARMS, FPS, TASKS, download

HERE = Path(__file__).resolve().parent
F = int(FPS)


def episodes(root):
    """Yields task, round, episode, human control by frame, arm position and gripper opening by frame: the same episodes as in mulligan_curves.py."""
    for task, (label, _, _) in TASKS.items():
        cache = {}
        for r in range(1, 6):
            e = pd.read_csv(root / "paper-evidence/real/collection" / task / f"r{r}" / "split_episodes.csv")
            for _, q in e[e["view"].isin(ARMS) & ~e.is_counterfactual.astype(bool)].iterrows():
                c = int(str(q.source_round)[1:]) if task == "routing" else r
                if c not in cache:
                    T = [pq.read_table(f, columns=["episode_index", "frame_index", "source", "observation.state"]) for f in sorted((root / f"real-{task}-d2-c{c:02d}-dagger-mixed" / "data").glob("*/*.parquet"))]
                    k, n, h = (np.concatenate([np.array(t[x]) for t in T]) for x in ("episode_index", "frame_index", "source"))
                    S = np.concatenate([np.array(t["observation.state"].to_pylist(), float) for t in T]); o = np.lexsort((n, k)); k, h, S = k[o], h[o], S[o]
                    cache[c] = {i: ((h[k == i] == 1).astype(int), S[k == i][:, [0, 1, 2, 6]]) for i in np.unique(k)}
                yield label, r, int(q.source_episode_index), *cache[c][int(q.source_episode_index)]


def back(S, a, b, eps, travel):
    """Seconds from the takeover at frame a until the arm first comes back, and until it leaves such positions again; None if it does not go back or is there at once."""
    step = np.linalg.norm(np.diff(S[:a, :3], axis=0), axis=1)
    j = np.flatnonzero(np.r_[np.cumsum(step[::-1])[::-1], 0.0] >= travel)
    if not len(j): return None
    H, K = np.arange(max(0, j[-1] + 1 - 20 * F), j[-1] + 1), np.arange(a, b)                # the 20 s before that point
    ok = ((np.linalg.norm(S[K, None, :3] - S[None, H, :3], axis=2) < eps) & (abs(S[K, None, 3] - S[None, H, 3]) < .2)).any(1)
    k = np.flatnonzero(ok)
    if ok[0] or not len(k): return None
    last = k[0]
    for m in k[1:]:
        if m - last > 3: break
        last = m
    return k[0] / F, (last + 1) / F


if __name__ == "__main__":
    root = Path(sys.argv[1]); download(root); rng = np.random.default_rng(1); C = []
    for task, r, ep, h, S in episodes(root):
        runs = np.flatnonzero(np.diff(np.r_[0, h, 0])).reshape(-1, 2)
        C += [(task, r, ep, S, a, b, (runs[i + 1][0] if i + 1 < len(runs) else len(h)) - b, i + 1 < len(runs)) for i, (a, b) in enumerate(runs)]
    names = list(dict.fromkeys(c[0] for c in C)); rows = []
    for eps, travel in ((.03, .05), (.02, .05), (.04, .05), (.02, .10), (.03, .10), (.04, .10)):
        print(f"tolerance {100 * eps:.0f} cm, at least {100 * travel:.0f} cm of movement earlier")
        for t in names:
            z = [(back(S, a, b, eps, travel), (b - a) / F) for u, _, _, S, a, b, *_ in C if u == t]
            if (eps, travel) == (.03, .05): rows += z
            Z = np.array([(*x, T) for x, T in z if x]); B = Z[rng.integers(0, len(Z), (2000, len(Z)))].mean(1)
            q = lambda i: f"{Z[:, 2].mean() / Z[:, i].mean():.1f} (%.1f to %.1f)" % tuple(np.percentile(B[:, 2] / B[:, i], [2.5, 97.5]))
            print(f"  {t}: {len(Z)} of {len(z)} corrections, seconds: first return {Z[:, 0].mean():.1f}, leaves {Z[:, 1].mean():.1f}, all {Z[:, 2].mean():.1f} | ratio from first return {q(0)}, until it leaves {q(1)}")
    print("after control was handed back, shortest third of the corrections of each round against the others")
    for t in names:
        R = np.array([((b - a) / F, again and gap < 10 * F, r) for u, r, _, _, a, b, gap, again in C if u == t and gap > 0], float)
        lo = np.array([x[0] <= np.quantile(R[R[:, 2] == x[2], 0], 1 / 3) for x in R]); d = []
        for _ in range(3000):
            i = rng.integers(0, len(R), len(R)); d.append(R[i][lo[i], 1].mean() - R[i][~lo[i], 1].mean())
        print(f"  {t}: {len(R)} corrections, {R[lo, 0].mean():.3f} s and {R[~lo, 0].mean():.3f} s; new takeover within 10 s {100 * R[lo, 1].mean():.0f}%% and {100 * R[~lo, 1].mean():.0f}%% (difference %.0f to %.0f points)" % tuple(100 * np.percentile(d, [2.5, 97.5])))
    with open(HERE / "mulligan_ratio.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("task,round,episode,takeover_at_s,correction_s,first_return_s,leaves_known_positions_s,policy_s_after,new_takeover".split(","))
        for (t, r, ep, _, a, b, gap, again), (x, T) in zip(C, rows): w.writerow([t, r, ep, round(a / F, 2), round(T, 2), *([round(v, 2) for v in x] if x else ["", ""]), round(gap / F, 2), int(again)])
