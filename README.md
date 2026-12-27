# Staffing a Repair Queue That Learns

Code, data and formal proofs for the paper "Staffing a Repair Queue That Learns: How Many
Robots per Person?" and its online supplement. Table, section and proposition numbers are
those of the paper; an S marks the supplement.

## Quick start

Needs Python 3, `gcc`, and Linux or macOS.

    pip install -r requirements.txt
    python scripts/check_paper.py       # random tests of the solvers and the theory, a few minutes
    python scripts/examples.py          # Table S1, the examples of Section 5 and other small numbers, about three minutes
    python scripts/paper_numbers.py     # the numerical section and the figures, from 70 minutes on two fast cores to several hours
    python scripts/robustness.py        # repair times that are not exponential (Section S10), about ten minutes
    python scripts/check_robustness.py  # the same solver against a simulation, a few minutes

`paper_numbers.py` prints the numbers and writes `results/main_cases.csv` and the figures in
`figures/` (`.pgf` files, as used in the paper, only if `pdflatex` is installed). With `--resume` it reuses finished cases. The C programs are compiled into
`build/` on first use.

## Contents

| Path | What it is |
|---|---|
| `src/model.py` | The plan, the benchmarks and the formulas of Section 5 |
| `src/exact.c` | Exact policy iteration over (n, N), and the profit of a given plan |
| `src/phase.c` | Profit of a plan and the best policy when repair times are not exponential |
| `src/schedule.c` | Exact value of fleets that depend only on the learning stage, the search for the best one, and an upper bound on all of them |
| `src/team.c` | Recursion (2) for one or several operators |
| `scripts/check_paper.py` | Random tests of the rent equivalence, Theorem 3 and each step of its proof, Propositions 3 to 6, Lemma S1 and the solvers |
| `scripts/examples.py` | Table S1, the examples of Sections 5.1 and 5.2, the times of Section 7.1 and `cbar` in Section S6 |
| `scripts/paper_numbers.py` | The computed results of Sections 7.2 to 7.5, S3 and S5 to S9, and Tables 2 and S2 |
| `scripts/robustness.py`, `scripts/check_robustness.py` | Section S10 and Table S13, and the check of its solver |
| `results/main_cases.csv` | Every case behind Tables 5, 6 and S4, one row per case |
| `results/robustness.csv` | Every case behind Section S10, one row per case and level of variation |
| `data/` | The measured learning data and the scripts that produce it, see `data/README.md` |
| `lean/` | Machine-checked proofs of part of the theory, see `lean/README.md` |

## Where each result comes from

`paper_numbers.py` labels every printed line with the kind of case.

| Result | Label |
|---|---|
| Tables 5 and 6, Figure 1b | `rare` |
| Table 6, Table S4, Table S8, Figures 1a and S1a | `main` |
| Figure 2 | `fail` |
| Table S5 | `cert` |
| Tables S6 and S7 | `batch` |
| Table S9, Figure S1b | `sens` |
| Figure S2 | `scale` |
| Table S10 | `bound` |
| Table S11 | `price` |
| Table S12 | `team` |
| Section 7.4 | `pilot` |
| Section S3, critical value | `critical` |
| Proposition 4, limits | `patient` |
| Section S8, range of `cbar` | `cbar` |

Results from other scripts:

| Result | Script |
|---|---|
| Table 3 (fits), learning curves of Section S2 | `data/mulligan_fit.py` |
| Table 3 (first and last values) | `data/mulligan_rounds.csv`, rows with arm `both` |
| Table S1, examples of Sections 5.1 and 5.2, times of Section 7.1, `cbar` in Section S6 | `scripts/examples.py` |
| Table S3 and Section S4 | `data/repair_ratio.py`, `data/mulligan_ratio.py` (both download recordings) |
| Number of repairs in Section 7.4, variation of repair times in Section S10 | `data/repair_statistics.py` |
| Table S13 | `scripts/robustness.py` |

## Units

Time is measured in mean teaching repairs at the first stage, switching included, and money
in the output of one running robot during that time. `r` includes the purchase cost.
`robots(task, ratio, s, fail=...)` in `src/model.py` gives the rates by stage for a handling
ratio, a switching time in seconds and a factor on the failure rate.
