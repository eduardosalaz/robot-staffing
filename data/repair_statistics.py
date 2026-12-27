"""Two results on the variation of repair times. Run: python data/repair_statistics.py   (no download). Needs numpy.

1. Section S10: squared coefficient of variation (CV2) of the length of corrections within training rounds, from mulligan_ratio.csv,
   and the same with a constant switching time that makes up 15% or 40% of the mean repair.
2. Sections 7.4 and 8: how many repairs of each kind distinguish a handling ratio of 3 from one of 1.8 with a power of 80% (two-sided test at 5%).
   The logarithm of a ratio of two independent averages over n repairs has variance (CV_quick^2 + CV_teach^2) / n, approximately, so
   n = (1.960 + 0.842)^2 (CV_quick^2 + CV_teach^2) / ln(3 / 1.8)^2.
   The CVs are the ones that repair_ratio.py prints for the RaC recordings (3 cm, 10 cm). The end of the quick repair is either the first
   return to a known pose or the moment at which the arms leave such poses. If repair_ratio.csv is present, they are computed from it."""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
# coefficients of variation: first return, leaving known poses, whole takeover
CV = {"Seal lid": (.87, .62, .42), "Pack burger": (.95, .70, .39), "Hang shirt": (1.01, .75, .54)}


def within_rounds():
    data = {}
    for x in csv.DictReader(open(HERE / "mulligan_ratio.csv")):
        data.setdefault(x["task"], {}).setdefault(x["round"], []).append(float(x["correction_s"]))
    for task, rounds in data.items():
        n = [len(v) for v in rounds.values()]
        yield task, np.average([np.var(v) / np.mean(v) ** 2 for v in rounds.values()], weights=n)


def variation():
    f = HERE / "repair_ratio.csv"
    if not f.exists():
        return CV
    rows = {}
    for x in csv.DictReader(open(f)):
        if x["first_return_s"] not in ("never", "at once"):
            rows.setdefault(x["task"], []).append([float(x[k]) for k in ("first_return_s", "leaves_known_states_s", "takeover_s")])
    return {t: tuple(np.std(v, 0) / np.mean(v, 0)) for t, v in rows.items()}


if __name__ == "__main__":
    print("CV2 of corrections within rounds; with switching at 15% and 40% of the repair")
    for task, v in within_rounds():
        print(f"  {task}: {v:.2f}; {v * .85 ** 2:.2f}, {v * .6 ** 2:.2f}")
    print("repairs of each kind for a power of 80%, ratio 3 against 1.8: quick repair ends at the first return, when leaving known poses")
    for task, (first, leave, whole) in variation().items():
        n = [(1.960 + .842) ** 2 * (c ** 2 + whole ** 2) / np.log(3 / 1.8) ** 2 for c in (first, leave)]
        print(f"  {task}: {np.ceil(n[0]):.0f}, {np.ceil(n[1]):.0f}")
