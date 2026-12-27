# Data

| File | Content | Source |
|---|---|---|
| `mulligan_episodes.csv` | Running time, correction time and takeovers per episode | Mulligan recordings (Ankile et al., 2026) |
| `mulligan_rounds.csv` | The same per training round, with 95% intervals | from `mulligan_episodes.csv` |
| `mulligan_ratio.csv` | Length of each correction and time until the arm is back | Mulligan recordings |
| `repair_ratio.csv` | The same for the RaC recordings (Hu et al., 2026). **Not included**, see below | RaC recordings |

## Scripts

    pip install -r requirements.txt -r requirements-data.txt
    python data/mulligan_curves.py FOLDER     # downloads about 0.4 GB, writes the first two files
    python data/mulligan_ratio.py FOLDER      # same folder, writes mulligan_ratio.csv
    python data/repair_ratio.py FOLDER2       # downloads about 3 GB, writes repair_ratio.csv
    python data/mulligan_fit.py               # fits the learning curves of Table 3, no download
    python data/repair_statistics.py          # variation of repair times and size of the experiment, no download

FOLDER is any folder for the downloaded recordings. The results in Section 7 need only the
fitted values, which are written in `src/model.py` (`TASKS`).

## Why repair_ratio.csv is missing

We found no license for the RaC recordings, so timings derived from them are not
redistributed here. `repair_ratio.py` recreates the file from the public recordings.
