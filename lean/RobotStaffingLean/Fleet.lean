import RobotStaffingLean.Queue

/-!
# The best fleet when teaching is valuable (Theorem 1 of the paper)

`gain P N W` is `G_N`, the largest value of `R + W a` over all stationary policies.
`IsBestFleet P W r N` says that `N` maximizes `G_N - r N` over all fleet sizes and is the
largest maximizer, which is the paper's tie-breaking.
-/

open Finset

namespace RobotStaffing

variable {P : Rates} {W r : ℝ}

/-- `G_N`: the supremum of `R + W a` over stationary policies. -/
noncomputable def gain (P : Rates) (N : ℕ) (W : ℝ) : ℝ :=
  sSup (Set.range fun o : Occ P N => o.value W)

lemma gain_eq_of_optimal {N : ℕ} {o : Occ P N} (h : o.IsOptimal W) :
    gain P N W = o.value W :=
  IsGreatest.csSup_eq ⟨⟨o, rfl⟩, by rintro _ ⟨o', rfl⟩; exact h o'⟩

/-- With no robots every policy earns 0. -/
lemma value_zero_fleet (o : Occ P 0) : o.value W = 0 := by
  simp [Occ.value, Occ.output, Occ.teachRate]

/-- If `w ≥ q - 1`, always teaching is optimal for every fleet (last claim of
Proposition 1), and `G_N = (1 + w) A_t (1 - B(N, A_t))`. -/
theorem gain_teach (hw : P.q - 1 ≤ P.lam * W) (N : ℕ) :
    gain P N W = (1 + P.lam * W) * (P.At * (1 - erlangB N P.At)) := by
  have hW : 0 ≤ W := by
    have h1 := P.one_lt_q
    exact nonneg_of_mul_nonneg_right (by linarith : 0 ≤ P.lam * W) P.lam_pos
  rw [← value_alwaysTeach P N W]
  apply gain_eq_of_optimal
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · intro o; rw [value_zero_fleet, value_zero_fleet]
  · exact (alwaysTeach_optimal_iff hN hW).mpr ((wUpper_lt P N).le.trans hw)

/-- Without learning (`W = 0`) quick repairs are optimal, and `G_N = A_q (1 - B(N, A_q))`. -/
theorem gain_quick (N : ℕ) : gain P N 0 = P.Aq * (1 - erlangB N P.Aq) := by
  rw [← value_neverTeach P N 0]
  apply gain_eq_of_optimal
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · intro o; rw [value_zero_fleet, value_zero_fleet]
  · refine (neverTeach_optimal_iff hN).mpr ?_
    unfold wLower
    rw [← xval_one P.Aq_pos hN, mul_zero]
    exact mul_nonneg (by linarith [P.one_lt_q]) (xval_pos P.Aq_pos le_rfl hN).le

/-- `N` maximizes profit `G_N - r N`, and every larger fleet earns strictly less. -/
def IsBestFleet (P : Rates) (W r : ℝ) (N : ℕ) : Prop :=
  (∀ K, gain P K W - r * K ≤ gain P N W - r * N) ∧
  ∀ K, N < K → gain P K W - r * K < gain P N W - r * N

lemma IsBestFleet.unique {N M : ℕ} (hN : IsBestFleet P W r N) (hM : IsBestFleet P W r M) :
    N = M := by
  rcases Nat.lt_trichotomy N M with h | h | h
  · exact absurd (hN.2 M h) (not_lt.mpr (hM.1 N))
  · exact h
  · exact absurd (hM.2 N h) (not_lt.mpr (hN.1 M))

/-! ### Marginal analysis for `c A (1 - B(N, A)) - r N` -/

section Marginal
variable {A c : ℝ}

lemma eta_strictAnti (hA : 0 < A) {m n : ℕ} (hm : 1 ≤ m) (h : m < n) :
    eta n A < eta m A := by
  induction n, h using Nat.le_induction with
  | base =>
    obtain ⟨k, rfl⟩ : ∃ k, m = k + 1 := ⟨m - 1, by omega⟩
    exact eta_succ_lt hA k
  | succ n hn ih =>
    obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
    exact (eta_succ_lt hA k).trans ih

lemma eta_antitone (hA : 0 < A) {m n : ℕ} (hm : 1 ≤ m) (h : m ≤ n) : eta n A ≤ eta m A := by
  rcases h.lt_or_eq with h | rfl
  exacts [(eta_strictAnti hA hm h).le, le_rfl]

lemma sum_eta (N : ℕ) : ∑ k ∈ range N, eta (k + 1) A = A * (1 - erlangB N A) := by
  induction N with
  | zero => simp
  | succ N ih => rw [sum_range_succ, ih]; unfold eta; simp only [Nat.add_sub_cancel]; ring

/-- `N η(N, A) ≤ A`, so `η(N, A) → 0`. -/
lemma mul_eta_le (hA : 0 < A) (N : ℕ) : (N : ℝ) * eta N A ≤ A := by
  have h : ∑ _k ∈ range N, eta N A ≤ ∑ k ∈ range N, eta (k + 1) A :=
    sum_le_sum fun k hk => eta_antitone hA (by omega) (by have := mem_range.mp hk; omega)
  rw [sum_const, card_range, nsmul_eq_mul, sum_eta] at h
  have := mul_pos hA (erlangB_pos hA N)
  linarith

/-- The set of fleets whose last robot pays for itself, together with 0. -/
def paying (A c r : ℝ) : Set ℕ := {n | n = 0 ∨ r ≤ c * eta n A}

lemma exists_isGreatest_paying (hA : 0 < A) (hc : 0 < c) (hr : 0 < r) :
    ∃ N, IsGreatest (paying A c r) N := by
  obtain ⟨K, hK⟩ := exists_nat_gt (c * A / r)
  have hb : ∀ n ∈ paying A c r, n ≤ K := by
    rintro n (rfl | hn)
    · exact Nat.zero_le _
    · have h1 := mul_le_mul_of_nonneg_left (mul_eta_le hA n) hc.le
      have h2 := mul_le_mul_of_nonneg_left hn (Nat.cast_nonneg n : (0 : ℝ) ≤ n)
      have h3 : (n : ℝ) ≤ c * A / r := by rw [le_div_iff₀ hr]; linarith
      exact_mod_cast (h3.trans hK.le)
  have hne : (paying A c r).Nonempty := ⟨0, Or.inl rfl⟩
  exact ⟨sSup (paying A c r), Nat.sSup_mem hne ⟨K, hb⟩, fun n hn => le_csSup ⟨K, hb⟩ hn⟩

lemma profit_step (N : ℕ) :
    (c * (A * (1 - erlangB (N + 1) A)) - r * (N + 1 : ℕ))
      - (c * (A * (1 - erlangB N A)) - r * N) = c * eta (N + 1) A - r := by
  unfold eta; simp only [Nat.add_sub_cancel]; push_cast; ring

lemma best_of_isGreatest (hA : 0 < A) (hc : 0 < c) {N : ℕ}
    (h : IsGreatest (paying A c r) N) :
    (∀ K, c * (A * (1 - erlangB K A)) - r * K ≤ c * (A * (1 - erlangB N A)) - r * N) ∧
    ∀ K, N < K →
      c * (A * (1 - erlangB K A)) - r * K < c * (A * (1 - erlangB N A)) - r * N := by
  have up : ∀ K, N < K →
      c * (A * (1 - erlangB K A)) - r * K < c * (A * (1 - erlangB N A)) - r * N := by
    intro K hK
    have hlt : ∀ n, N < n → c * eta n A < r := fun n hn => by
      by_contra hge
      exact absurd (h.2 (Or.inr (not_lt.mp hge))) (by omega)
    induction K, hK using Nat.le_induction with
    | base => have := profit_step (A := A) (c := c) (r := r) N
              have := hlt (N + 1) (by omega); linarith
    | succ K hK ih => have := profit_step (A := A) (c := c) (r := r) K
                      have := hlt (K + 1) (by omega); linarith
  have down : ∀ j ≤ N, c * (A * (1 - erlangB (N - j) A)) - r * (N - j : ℕ)
      ≤ c * (A * (1 - erlangB N A)) - r * N := by
    intro j
    induction j with
    | zero => intro _; simp
    | succ j ih =>
      intro hj
      have ih := ih (by omega)
      have hs := profit_step (A := A) (c := c) (r := r) (N - (j + 1))
      rw [show N - (j + 1) + 1 = N - j by omega] at hs
      have hN : r ≤ c * eta N A := by
        rcases h.1 with h0 | h0
        · omega
        · exact h0
      have := mul_le_mul_of_nonneg_left
        (eta_antitone hA (show 1 ≤ N - j by omega) (Nat.sub_le N j)) hc.le
      linarith
  refine ⟨fun K => ?_, up⟩
  rcases Nat.lt_or_ge N K with hK | hK
  · exact (up K hK).le
  · have := down (N - K) (Nat.sub_le _ _)
    rwa [show N - (N - K) = K by omega] at this

end Marginal

/-! ### Theorem 1 -/

/-- The best fleet when learning is ignored is the largest `N` with `η(N, A_q) ≥ r`
(or 0 if there is none). -/
theorem bestFleet_today_iff (hr : 0 < r) (N : ℕ) :
    IsBestFleet P 0 r N ↔ IsGreatest {n | n = 0 ∨ r ≤ eta n P.Aq} N := by
  have key : ∀ M, IsGreatest (paying P.Aq 1 r) M → IsBestFleet P 0 r M := by
    intro M hM
    have := best_of_isGreatest P.Aq_pos one_pos hM
    simpa only [IsBestFleet, gain_quick, one_mul] using this
  have hs : {n | n = 0 ∨ r ≤ eta n P.Aq} = paying P.Aq 1 r := by simp [paying]
  rw [hs]
  refine ⟨fun h => ?_, key N⟩
  obtain ⟨M, hM⟩ := exists_isGreatest_paying P.Aq_pos one_pos hr
  rwa [h.unique (key M hM)]

/-- **Theorem 1, the formula.** If `w ≥ q - 1`, the best fleet is the largest `N` with
`(1 + w) η(N, A_t) ≥ r` (or 0 if there is none). -/
theorem bestFleet_iff (hr : 0 < r) (hw : P.q - 1 ≤ P.lam * W) (N : ℕ) :
    IsBestFleet P W r N ↔
      IsGreatest {n | n = 0 ∨ r ≤ (1 + P.lam * W) * eta n P.At} N := by
  have hc : 0 < 1 + P.lam * W := by linarith [P.one_lt_q]
  have key : ∀ M, IsGreatest (paying P.At (1 + P.lam * W) r) M → IsBestFleet P W r M := by
    intro M hM
    have := best_of_isGreatest P.At_pos hc hM
    simpa only [IsBestFleet, gain_teach hw] using this
  refine ⟨fun h => ?_, key N⟩
  obtain ⟨M, hM⟩ := exists_isGreatest_paying P.At_pos hc hr
  rw [h.unique (key M hM)]
  exact hM

/-- A best fleet exists (and is unique by `IsBestFleet.unique`). -/
theorem exists_bestFleet (hr : 0 < r) (hw : P.q - 1 ≤ P.lam * W) :
    ∃ N, IsBestFleet P W r N := by
  have hc : 0 < 1 + P.lam * W := by linarith [P.one_lt_q]
  obtain ⟨M, hM⟩ := exists_isGreatest_paying P.At_pos hc hr
  exact ⟨M, (bestFleet_iff hr hw M).mpr hM⟩

/-- **Theorem 1, the comparison.** Let `N₀ ≥ 1` be the best fleet when learning is ignored
and `N*` the best fleet with `w ≥ q - 1`. Then `N* < N₀` iff `(1 + w) η(N₀, A_t) < r`. -/
theorem bestFleet_lt_iff (hr : 0 < r) (hw : P.q - 1 ≤ P.lam * W) {N0 Nstar : ℕ}
    (_h0 : IsBestFleet P 0 r N0) (h1 : 1 ≤ N0) (hs : IsBestFleet P W r Nstar) :
    Nstar < N0 ↔ (1 + P.lam * W) * eta N0 P.At < r := by
  have hc : 0 < 1 + P.lam * W := by linarith [P.one_lt_q]
  have hg := (bestFleet_iff hr hw Nstar).mp hs
  constructor
  · intro hlt
    by_contra hge
    exact absurd (hg.2 (Or.inr (not_lt.mp hge))) (by omega)
  · intro hlt
    by_contra hge
    have hle : N0 ≤ Nstar := not_lt.mp hge
    have hN : r ≤ (1 + P.lam * W) * eta Nstar P.At := by
      rcases hg.1 with h | h
      · omega
      · exact h
    have := mul_le_mul_of_nonneg_left (eta_antitone P.At_pos h1 hle) hc.le
    linarith

end RobotStaffing
