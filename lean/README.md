# Lean check of "Staffing a Repair Queue That Learns"

Lean 4 (v4.38.0-rc2) with Mathlib. There is no `sorry`, and every main theorem depends only
on Lean's three standard axioms.

## Build

    lake exe cache get
    lake build

`elan` downloads the right Lean version by itself. The build prints the axioms of each theorem.

## What is proved

| Paper | Lean name | File |
|---|---|---|
| Lemma 3, strict convexity of B(N, A) | `erlangB_strict_convex` | `Erlang.lean` |
| Lemma 3, monotone ratio | `erlangB_ratio_antitone` | `Erlang.lean` |
| Proposition 2(i), always teaching | `alwaysTeach_optimal_iff` | `Queue.lean` |
| Proposition 2(ii), never teaching | `neverTeach_optimal_iff` | `Queue.lean` |
| Proposition 1, threshold rule and ordered losses | `threshold_optimal` | `Threshold.lean` |
| Proposition 1, last claim (w >= q - 1) | `gain_teach` | `Fleet.lean` |
| Best fleet N0 without learning | `bestFleet_today_iff` | `Fleet.lean` |
| Theorem 1, formula for N* | `bestFleet_iff`, `exists_bestFleet` | `Fleet.lean` |
| Theorem 1, when N* < N0 | `bestFleet_lt_iff` | `Fleet.lean` |
| Proposition 3(i) | `formula_isMaxFleet`, `formula_lt_iff` | `Extend.lean` |
| Proposition 3(ii), (iii), (iv) | `best_le_of_test`, `best_lt_of_test`, `best_gt_of_test` | `Extend.lean` |
| Proposition 3, finitely many checks | `finitely_many_checks` | `Extend.lean` |
| Lemma 1(i), value and maximizers | `planValue_linear`, `planValue_maximizers` | `Recursion.lean` |
| Lemma 1(ii) | `planValue_mono` | `Recursion.lean` |
| Recursion (2) has a solution | `exists_planValue` | `Recursion.lean` |

`Check.lean` reproduces three numbers of the paper: the 0.486 limit for three robots
(exactly 17/35), and the fleets N0 = 6 and N* = 5 for r = 0.5 and w = 1.

## How the model is stated

For N robots, a stationary policy is given by its long-run time shares (`Occ`): the share of
time with n broken robots, and the shares spent on quick and teaching repairs in each state.
They must satisfy the balance equations. Randomized rules and idling are included.
A policy is optimal if no other has a larger R + W a.

## What is not covered

- The step from the continuous-time queue to these time shares. It is standard theory, but it
  is assumed here. The same holds for the claim that stationary policies are enough.
- Propositions 4 to 6, Theorems 2 and 3, Lemma 2, Lemma S1, and the corollaries.
- The data and the numerical results, apart from the three numbers above.

## Proofs that differ from the paper

**Proposition 1.** The paper takes the relative values from the theory of average-reward
problems. Here the optimality equations are solved directly: for a trial gain G they give
the losses one after the other, and a suitable G exists by the intermediate value theorem.

**Lemma 3.** The paper uses an integral representation. The Lean proof is an induction on N from the
recursion B(N+1) = A B(N) / (N + 1 + A B(N)). With n = N + 1 and b = B(N), it carries

    P = A^2 (A+n+1) b^2 + A (2n^2+2n-A^2-An-2A) b + n ((n-A)^2+n-2A) > 0
    V = 2A (A+n+1) b + 2n^2+2n-A^2-An-2A > 0

P > 0 is exactly strict convexity at that step.
