"""Takeover rates and correction lengths from the released Mulligan robot data.

Downloads the frame tables (no videos, about 0.4 GB) of the 19 real-robot collection
rounds and the paper's collection records from huggingface.co/mulligan, at the
revisions pinned by github.com/ankile/mulligan, then measures per training round:
takeovers per hour of robot running, seconds per correction, and their learning
exponents. Replayed (counterfactual) starts are left out.

Needs numpy, pandas, pyarrow. Run: python data/mulligan_curves.py DATA_FOLDER
Writes mulligan_rounds.csv and mulligan_episodes.csv next to this script.
"""
import concurrent.futures as cf
import csv
import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
HF = "https://huggingface.co"
CATALOG = "https://raw.githubusercontent.com/ankile/mulligan/main/release/datasets.csv"
TASKS = {"square": ("Thread nut", 5, 50), "marker": ("Insert marker", 5, 50), "routing": ("Route cable", 9, 100)}
ARMS = {"baseline_no_cf": "HG-DAgger", "mulligan_with_cf": "HG-DAgger+Mulligan"}
FPS = 15.0


def get(url):
    for k in range(4):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except OSError as e:
            err = e
    raise err


def download(root):
    rev = {r["repo"].split("/")[-1]: r["revision"] for r in csv.DictReader(io.StringIO(get(CATALOG).decode()))}
    jobs = []
    names = [(f"real-{t}-d2-c{c:02d}-dagger-mixed", "data/") for t, v in TASKS.items() for c in range(1, v[1] + 1)]
    for name, prefix in names + [("paper-evidence", "real/collection")]:
        rv = rev.get(name, "main")
        for x in json.loads(get(f"{HF}/api/datasets/mulligan/{name}/tree/{rv}?recursive=true")):
            if x["type"] == "file" and x["path"].startswith(prefix):
                jobs.append((name, rv, x["path"], x["size"]))

    def one(j):
        name, rv, path, size = j
        f = root / name / path
        if not (f.exists() and f.stat().st_size == size):
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(get(f"{HF}/datasets/mulligan/{name}/resolve/{rv}/{path}"))

    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(one, jobs))


def episodes(root):
    rows = []
    for task, (label, _, step) in TASKS.items():
        cache = {}

        def frames(c):
            if c not in cache:
                fs = sorted((root / f"real-{task}-d2-c{c:02d}-dagger-mixed" / "data").glob("*/*.parquet"))
                d = pd.concat([pq.read_table(f, columns=["episode_index", "frame_index", "source"]).to_pandas() for f in fs])
                d = d.sort_values(["episode_index", "frame_index"])
                cache[c] = {k: g.source.to_numpy() for k, g in d.groupby("episode_index")}
            return cache[c]

        for r in range(1, 6):
            e = pd.read_csv(root / "paper-evidence/real/collection" / task / f"r{r}" / "split_episodes.csv")
            for arm, arm_label in ARMS.items():
                for _, q in e[(e["view"] == arm) & ~e.is_counterfactual.astype(bool)].iterrows():
                    c = int(str(q.source_round)[1:]) if task == "routing" else r
                    s = frames(c)[int(q.source_episode_index)]
                    assert len(s) == q.saved_frames
                    h = (s == 1).astype(int)  # 1 = human control, 0 = policy
                    takeovers = int((np.diff(np.r_[0, h]) == 1).sum())
                    rows.append((label, arm_label, r, 100 + (r - 1) * step, (h == 0).sum() / FPS, h.sum() / FPS, takeovers))
    return pd.DataFrame(rows, columns=["task", "arm", "round", "training_episodes", "running_s", "correcting_s", "takeovers"])


def exponent(T, what):
    """T rows: training episodes, running s, correcting s, takeovers. Weighted log-log slope, sign flipped."""
    x, w = np.log(T[:, 0]), T[:, 3]
    if what == "rate":  # Poisson regression with running time as exposure
        X, b = np.c_[np.ones(len(x)), x - x.mean()], np.array([np.log(T[:, 3].sum() / T[:, 1].sum()), 0.0])
        for _ in range(40):
            m = T[:, 1] * np.exp(X @ b)
            b = b + np.linalg.solve(X.T @ (m[:, None] * X), X.T @ (T[:, 3] - m))
        return -b[1]
    y = np.log(T[:, 2] / (T[:, 3] if what == "length" else T[:, 1]))
    xm, ym = (w * x).sum() / w.sum(), (w * y).sum() / w.sum()
    return -(w * (x - xm) * (y - ym)).sum() / (w * (x - xm) ** 2).sum()


def main(root):
    download(root)
    E = episodes(root)
    E.to_csv(HERE / "mulligan_episodes.csv", index=False)
    cols = ["running_s", "correcting_s", "takeovers"]
    rng = np.random.default_rng(0)
    out = []
    both = E.assign(arm="both")
    for key, g in pd.concat([E, both]).groupby(["task", "arm", "training_episodes"]):
        a = g[cols].to_numpy(float)
        s = a[rng.integers(0, len(a), (4000, len(a)))].sum(1)
        t = a.sum(0)
        ci = lambda z: np.percentile(z, [2.5, 97.5])
        out.append((*key, len(a), int(t[2]), t[0] / 60, t[2] / t[0] * 3600, *ci(s[:, 2] / s[:, 0] * 3600),
                    t[1] / t[2], *ci(s[:, 1] / s[:, 2]), t[0] / t[1], 100 * t[1] / (t[0] + t[1])))
    R = pd.DataFrame(out, columns=["task", "arm", "training_episodes", "episodes", "takeovers", "running_min", "takeovers_per_h", "takeovers_lo",
                                   "takeovers_hi", "correction_s", "correction_lo", "correction_hi", "offered_load_At", "human_share_pct"])
    R.round(3).to_csv(HERE / "mulligan_rounds.csv", index=False)
    print(R[R.arm == "both"].round(2).to_string(index=False))
    print("\nLearning exponents [95% interval, resampling episodes], both arms pooled")
    for task, g in both.groupby("task"):
        gs = [(x, v[cols].to_numpy(float)) for x, v in g.groupby("training_episodes")]
        T = np.array([[x, *a.sum(0)] for x, a in gs])
        for what in ("rate", "length", "ratio"):
            b = [exponent(np.array([[x, *a[rng.integers(0, len(a), len(a))].sum(0)] for x, a in gs]), what) for _ in range(1000)]
            print(f"{task:14s} {what:7s} {exponent(T, what):5.2f} [{np.percentile(b, 2.5):.2f}, {np.percentile(b, 97.5):.2f}]")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
