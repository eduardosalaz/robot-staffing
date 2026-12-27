"""Evidence on q, the time of a teaching repair over that of a quick one, from the public RaC recordings (Hu et al., IEEE T-RO 2026).

For every human takeover it measures how long the robot needs to get back to a state that it passed through before the failure
(a stand-in for a quick repair) and how long the whole takeover lasts (recovery plus demonstrated correction: a teaching repair).
Run: python data/repair_ratio.py DATA_FOLDER    Downloads about 3 GB of tables (no video) on the first run, keeps about 0.3 GB.
Needs numpy and pyarrow. Writes repair_ratio.csv next to this script."""
import concurrent.futures as cf, csv, io, json, sys, urllib.request
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
HF, USER, FPS = "https://huggingface.co", "huzheyuan", 60
COLLECTION = "huzheyuan/rac-scaling-recovery-and-correction-6b074e26a1c05ba229d8274b"
TASKS = {"lid": "Seal lid", "burger": "Pack burger", "hang": "Hang shirt"}
SKIP = {"real_lid_round1_0619"}      # not collected with the rule that ends an episode after the correction: most takeovers were handed back
GAP, GRIP = 90, 150.0                # human segments at most 1.5 s apart are one takeover; gripper openings within 150 of 850 count as equal


def get(url):
    for _ in range(4):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except OSError as e:
            err = e
    raise err


def download(root):
    import pyarrow.parquet as pq
    root.mkdir(parents=True, exist_ok=True)
    names = [x["id"].split("/")[1] for x in json.loads(get(f"{HF}/api/collections/{COLLECTION}"))["items"] if x["type"] == "dataset"]
    for n in (n for n in names if "round" in n and "round0" not in n and n not in SKIP):
        if (root / f"{n}.npz").exists():
            continue

        def one(f):
            T = pq.read_table(io.BytesIO(get(f"{HF}/datasets/{USER}/{n}/resolve/main/{f['path']}")), columns=["observation.state", "is_intervention"])
            return f["path"].split("_")[-1][:6], np.array(T["observation.state"].to_pylist(), np.float32), np.array([bool(np.ravel(v)[0]) for v in T["is_intervention"].to_pylist()])
        files = [f for f in json.loads(get(f"{HF}/api/datasets/{USER}/{n}/tree/main/data/chunk-000")) if f["path"].endswith(".parquet")]
        with cf.ThreadPoolExecutor(12) as ex:
            rows = list(ex.map(one, files))
        np.savez_compressed(root / f"{n}.npz", **{k + e: v for e, S, x in rows for k, v in (("s", S), ("x", x))})
        print("downloaded", n, flush=True)


def takeovers(x):
    """[first frame, end, policy frames before, policy frames after] of each takeover."""
    e = np.flatnonzero(np.diff(x.astype(int))); b = np.r_[0, e + 1, len(x)]; out = []
    for a, c in zip(b, b[1:]):
        if x[a]:
            if out and a - out[-1][1] <= GAP: out[-1][1] = c
            else: out.append([a, c])
    return [(a, c, a - (out[i - 1][1] if i else 0), (out[i + 1][0] if i + 1 < len(out) else len(x)) - c) for i, (a, c) in enumerate(out)]


def events(root):
    for f in sorted(root.glob("*.npz")):
        n = f.stem; z = np.load(f); task = next(t for t in TASKS if t in n)
        if n in SKIP: continue
        for k in (k for k in z.files if k[0] == "x"):
            x, S = z[k], z["s" + k[1:]]; T = takeovers(x)
            # lid and burger: the takeover that ends the episode. shirt: takeovers after which the policy ran for at least a second
            keep = [u for u in T if u[3] >= FPS] if task == "hang" else [u for u in T[-1:] if u[3] == 0]
            for a, b, before, _ in keep:
                if before >= 2 * FPS and b - a >= FPS: yield task, n, k[1:], S, a, b


def recovery(S, a, b, eps, travel):
    """Frames from the takeover until the robot first comes within eps (m, both arms, same gripper openings) of a pose that it had at least
    `travel` metres of movement earlier, and until it leaves such poses again. 'at once': already there. 'never': no such return."""
    X = np.c_[S[:, 0:3], S[:, 10:13]]; h = X[:a]
    step = np.maximum(np.linalg.norm(np.diff(h[:, :3], axis=0), axis=1), np.linalg.norm(np.diff(h[:, 3:], axis=0), axis=1))
    j = np.flatnonzero(np.r_[np.cumsum(step[::-1])[::-1], 0.0] >= travel)
    if not len(j): return "never"
    H, K = np.arange(max(0, j[-1] + 1 - 20 * FPS), j[-1] + 1, 4), np.arange(a, b, 3)      # the 20 s before that point
    far = np.maximum(np.linalg.norm(X[K, None, :3] - X[None, H, :3], axis=2), np.linalg.norm(X[K, None, 3:] - X[None, H, 3:], axis=2))
    ok = ((far < eps) & (abs(S[K, None, 9] - S[None, H, 9]) < GRIP) & (abs(S[K, None, 19] - S[None, H, 19]) < GRIP)).any(1)
    if ok[0]: return "at once"
    k = np.flatnonzero(ok)
    if not len(k): return "never"
    last = k[0]
    for m in k[1:]:
        if m - last > 10: break
        last = m
    return K[k[0]] - a, K[last] - a


def main(root):
    download(root)
    E = list(events(root)); rng = np.random.default_rng(1); rows = []
    for eps, travel in ((.03, .10), (.02, .10), (.04, .10), (.03, .05), (.03, .15), (.02, .05), (.02, .15), (.04, .05), (.04, .15)):
        print(f"tolerance {100 * eps:.0f} cm, at least {100 * travel:.0f} cm of movement earlier")
        for t, name in TASKS.items():
            r = [(recovery(S, a, b, eps, travel), b - a, n, k, a) for task, n, k, S, a, b in E if task == t]
            z = np.array([(x[0], x[1], T) for x, T, *_ in r if isinstance(x, tuple)]) / FPS
            if (eps, travel) == (.03, .10):
                rows += [(name, n, k, round(a / FPS, 2), *(np.round(np.array(x) / FPS, 2) if isinstance(x, tuple) else (x, x)), round(T / FPS, 2)) for x, T, n, k, a in r]
            boot = z[rng.integers(0, len(z), (2000, len(z)))].mean(1)
            def q(s, c):
                lo, hi = np.percentile((s + boot[:, 2]) / (s + boot[:, c]), [2.5, 97.5])
                return f"{(s + z[:, 2].mean()) / (s + z[:, c].mean()):.1f} ({lo:.1f} to {hi:.1f})"
            none, once = (np.mean([x[0] == w for x in r]) for w in ("never", "at once"))
            print(f"  {name}: {len(z)} of {len(r)} takeovers (never {100 * none:.0f}%, at once {100 * once:.0f}%), seconds: first return {z[:, 0].mean():.1f}, leaves {z[:, 1].mean():.1f}, all {z[:, 2].mean():.1f} |",
                  "q from first return: " + ", ".join(f"+{s}s {q(s, 0)}" for s in (0, 2, 5, 10)), "| q until it leaves: " + ", ".join(f"+{s}s {q(s, 1)}" for s in (0, 2, 5, 10)),
                  "| variation " + " ".join(f"{v:.2f}" for v in z.std(0) / z.mean(0)), flush=True)
    with open(HERE / "repair_ratio.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["task", "round", "episode", "takeover_at_s", "first_return_s", "leaves_known_states_s", "takeover_s"]); w.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
