import RobotStaffingLean.Extend
import RobotStaffingLean.Recursion

/-!
# Checks against the numbers printed in the paper, and the axiom audit

These examples show that the definitions reproduce entries of the paper's tables, so the
theorems are not vacuous. Rates of Table 2: `λ = 10`, `μq = 60`, `μt = 30`, so `q = 2`.
-/

namespace RobotStaffing

/-- The rates of Table 2. -/
noncomputable def table2 : Rates where
  lam := 10
  muQ := 60
  muT := 30
  lam_pos := by norm_num
  muT_pos := by norm_num
  muT_lt := by norm_num

lemma table2_At : table2.At = 3 := by norm_num [Rates.At, table2]
lemma table2_Aq : table2.Aq = 6 := by norm_num [Rates.Aq, table2]
lemma table2_q : table2.q = 2 := by norm_num [Rates.q, table2]

lemma eta_of_values {N : ℕ} {A a b : ℝ} (h1 : erlangB N A = a) (h2 : erlangB (N + 1) A = b) :
    eta (N + 1) A = A * (a - b) := by unfold eta; simp only [Nat.add_sub_cancel, h1, h2]

lemma B3_3 : erlangB 3 3 = 9 / 26 := by
  norm_num [erlangB_succ (show (0 : ℝ) < 3 by norm_num)]

/-- Supplement, Table S1, first row: with three robots, always teaching is optimal
from `w = 17/35 ≈ 0.486`. -/
example : wUpper table2 3 = 17 / 35 := by
  unfold wUpper; rw [table2_At, table2_q, B3_3]; norm_num

lemma greatest_of {A c r : ℝ} (hA : 0 < A) (hc : 0 < c) {N : ℕ}
    (h1 : r ≤ c * eta N A) (h2 : c * eta (N + 1) A < r) :
    IsGreatest {n | n = 0 ∨ r ≤ c * eta n A} N := by
  refine ⟨Or.inr h1, ?_⟩
  rintro n (rfl | hn)
  · exact Nat.zero_le _
  · by_contra hlt
    have := mul_le_mul_of_nonneg_left
      (eta_antitone hA (show 1 ≤ N + 1 by omega) (show N + 1 ≤ n by omega)) hc.le
    linarith

/-- Table 2, `r = 0.5`, `w = 1`: the best fleet has 5 robots. -/
example : IsBestFleet table2 (1 / 10) (1 / 2) 5 := by
  have hA : (0 : ℝ) < 3 := by norm_num
  have hl : table2.lam = 10 := rfl
  rw [bestFleet_iff (by norm_num) (by rw [table2_q, hl]; norm_num), table2_At, hl]
  apply greatest_of hA (by norm_num)
  · rw [eta_of_values (N := 4) rfl rfl]; norm_num [erlangB_succ hA]
  · rw [eta_of_values (N := 5) rfl rfl]; norm_num [erlangB_succ hA]

/-- Table 2, `r = 0.5`: ignoring learning, the best fleet has `N₀ = 6` robots. -/
example : IsBestFleet table2 0 (1 / 2) 6 := by
  have hA : (0 : ℝ) < 6 := by norm_num
  rw [bestFleet_today_iff (by norm_num), table2_Aq]
  have := greatest_of (r := 1 / 2) hA one_pos (N := 6)
    (by rw [eta_of_values (N := 5) rfl rfl]; norm_num [erlangB_succ hA])
    (by rw [eta_of_values (N := 6) rfl rfl]; norm_num [erlangB_succ hA])
  simpa only [one_mul] using this

end RobotStaffing

open RobotStaffing
#print axioms erlangB_strict_convex
#print axioms erlangB_ratio_antitone
#print axioms alwaysTeach_optimal_iff
#print axioms neverTeach_optimal_iff
#print axioms bestFleet_today_iff
#print axioms bestFleet_iff
#print axioms exists_bestFleet
#print axioms bestFleet_lt_iff
#print axioms gain_teach
#print axioms threshold_optimal
#print axioms formula_isMaxFleet
#print axioms formula_lt_iff
#print axioms best_le_of_test
#print axioms best_lt_of_test
#print axioms best_gt_of_test
#print axioms finitely_many_checks
#print axioms planValue_linear
#print axioms planValue_maximizers
#print axioms planValue_mono
#print axioms exists_planValue
