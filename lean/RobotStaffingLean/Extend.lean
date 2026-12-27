import RobotStaffingLean.Threshold

/-!
# Closed-form tests for the best fleet (Proposition 3 of the paper)

`lowerL` and `upperU` are `L_N` and `U_N`. Conditions of the form
`U_N - r N < max_k (L_k - r k)` are stated as "there is a `k` with `U_N - r N < L_k - r k`".
-/

namespace RobotStaffing

variable {P : Rates} {W r : ℝ}

/-- Value of quick repairs only, `A_q (1 - B_q)`. -/
noncomputable def quickVal (P : Rates) (N : ℕ) : ℝ := P.Aq * (1 - erlangB N P.Aq)
/-- Value of teaching only, `(1 + w) A_t (1 - B_t)`. -/
noncomputable def teachVal (P : Rates) (N : ℕ) (w : ℝ) : ℝ :=
  (1 + w) * (P.At * (1 - erlangB N P.At))

/-- `L_N`. -/
noncomputable def lowerL (P : Rates) (N : ℕ) (w : ℝ) : ℝ := max (quickVal P N) (teachVal P N w)

/-- `U_N`: exact outside the limits of Proposition 2, a straight line between them. -/
noncomputable def upperU (P : Rates) (N : ℕ) (w : ℝ) : ℝ :=
  if w ≤ wLower P N then quickVal P N
  else if wUpper P N ≤ w then teachVal P N w
  else (1 - (w - wLower P N) / (wUpper P N - wLower P N)) * quickVal P N
    + (w - wLower P N) / (wUpper P N - wLower P N) * teachVal P N (wUpper P N)

lemma wUpper_nonneg (P : Rates) (N : ℕ) : 0 ≤ wUpper P N := by
  have hq := P.one_lt_q
  have h1 := erlangB_le_one P.At_pos N
  have h2 := erlangB_pos P.At_pos N
  exact div_nonneg (mul_nonneg (by linarith) (by linarith))
    (by have := mul_pos (sub_pos.mpr hq) h2; linarith)

lemma wUpper_mono (P : Rates) {M N : ℕ} (h : M ≤ N) : wUpper P M ≤ wUpper P N := by
  have hq := sub_pos.mpr P.one_lt_q
  have hB := (erlangB_strictAnti P.At_pos).antitone h
  have h1 := erlangB_pos P.At_pos M
  have h2 := erlangB_pos P.At_pos N
  unfold wUpper
  have p1 := mul_pos hq h1
  have p2 := mul_pos hq h2
  rw [div_le_div_iff₀ (by linarith) (by linarith)]
  have := mul_le_mul_of_nonneg_left hB hq.le
  have := mul_le_mul_of_nonneg_left hB (mul_pos hq hq).le
  nlinarith

lemma quickVal_zero (P : Rates) : quickVal P 0 = 0 := by simp [quickVal]
lemma teachVal_zero (P : Rates) (w : ℝ) : teachVal P 0 w = 0 := by simp [teachVal]
lemma gain_zero (P : Rates) (W : ℝ) : gain P 0 W = 0 := by
  rw [gain_eq_of_optimal (o := alwaysTeach P 0)
    (fun o => by rw [value_zero_fleet, value_zero_fleet]), value_zero_fleet]

/-- `L_N ≤ G_N`. -/
theorem lowerL_le_gain (hW : 0 ≤ W) (N : ℕ) : lowerL P N (P.lam * W) ≤ gain P N W := by
  refine max_le ?_ ?_
  · unfold quickVal; rw [← value_neverTeach P N W]; exact value_le_gain hW _
  · unfold teachVal; rw [← value_alwaysTeach P N W]; exact value_le_gain hW _

/-- `G_N` is known exactly when teaching everywhere is optimal. -/
lemma gain_of_upper (hW : 0 ≤ W) {N : ℕ} (h : wUpper P N ≤ P.lam * W) :
    gain P N W = teachVal P N (P.lam * W) := by
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · rw [gain_zero, teachVal_zero]
  · unfold teachVal
    rw [← value_alwaysTeach P N W]
    exact gain_eq_of_optimal ((alwaysTeach_optimal_iff hN hW).mpr h)

/-- `G_N ≤ U_N`. The value of a fixed policy is linear in `w`. -/
theorem gain_le_upperU (hW : 0 ≤ W) (N : ℕ) : gain P N W ≤ upperU P N (P.lam * W) := by
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · rw [gain_zero]; unfold upperU
    simp only [quickVal_zero, teachVal_zero, mul_zero, add_zero]
    split_ifs <;> exact le_rfl
  unfold upperU
  split_ifs with h1 h2
  · unfold quickVal
    rw [← value_neverTeach P N W]
    exact (gain_eq_of_optimal ((neverTeach_optimal_iff hN).mpr h1)).le
  · exact (gain_of_upper hW h2).le
  · have h1 := not_le.mp h1
    have h2 := not_le.mp h2
    have hl := P.lam_pos
    have hd : 0 < wUpper P N - wLower P N := by linarith
    set s := (P.lam * W - wLower P N) / (wUpper P N - wLower P N) with hs
    have hs0 : 0 ≤ s := div_nonneg (by linarith) hd.le
    have hs1 : s ≤ 1 := (div_le_one hd).mpr (by linarith)
    obtain ⟨o, ho⟩ := exists_optimal (P := P) N hW
    rw [gain_eq_of_optimal ho]
    have ha : o.value (wLower P N / P.lam) ≤ quickVal P N := by
      unfold quickVal
      rw [← value_neverTeach P N (wLower P N / P.lam)]
      exact (neverTeach_optimal_iff hN).mpr (by rw [mul_div_cancel₀ _ hl.ne']) o
    have hb : o.value (wUpper P N / P.lam) ≤ teachVal P N (wUpper P N) := by
      have h := (alwaysTeach_optimal_iff (P := P) hN
        (div_nonneg (wUpper_nonneg P N) hl.le)).mpr (by rw [mul_div_cancel₀ _ hl.ne']) o
      rwa [value_alwaysTeach, mul_div_cancel₀ _ hl.ne'] at h
    have hlin : o.value W = (1 - s) * o.value (wLower P N / P.lam)
        + s * o.value (wUpper P N / P.lam) := by
      have hsw : s * (wUpper P N - wLower P N) = P.lam * W - wLower P N := by
        rw [hs]; exact div_mul_cancel₀ _ hd.ne'
      have hWW : W = (1 - s) * (wLower P N / P.lam) + s * (wUpper P N / P.lam) := by
        field_simp; linarith
      unfold Occ.value
      linear_combination o.teachRate * hWW
    rw [hlin]
    exact add_le_add (mul_le_mul_of_nonneg_left ha (by linarith))
      (mul_le_mul_of_nonneg_left hb hs0)

/-- `N` maximizes `G_N - r N` (ties allowed): a best fleet in the sense of Proposition 3. -/
def IsMaxFleet (P : Rates) (W r : ℝ) (N : ℕ) : Prop :=
  ∀ K, gain P K W - r * K ≤ gain P N W - r * N

/-- **Proposition 3(i).** Let `F ≥ 1` be the fleet given by the formula of Theorem 1, and let
`w ≥ w̄(F)`. If `U_N - r N ≤ U_F - r F` for all `N > F`, then `F` is a best fleet. -/
theorem formula_isMaxFleet (hW : 0 ≤ W) {F : ℕ}
    (hF : IsGreatest {n | n = 0 ∨ r ≤ (1 + P.lam * W) * eta n P.At} F)
    (hw : wUpper P F ≤ P.lam * W)
    (hU : ∀ N, F < N → upperU P N (P.lam * W) - r * N ≤ upperU P F (P.lam * W) - r * F) :
    IsMaxFleet P W r F := by
  have hc : 0 < 1 + P.lam * W := by have := P.lam_pos; positivity
  have hUF : upperU P F (P.lam * W) ≤ gain P F W := by
    rcases Nat.eq_zero_or_pos F with rfl | hF1
    · rw [gain_zero]; unfold upperU
      simp only [quickVal_zero, teachVal_zero, mul_zero, add_zero]
      split_ifs <;> exact le_rfl
    · unfold upperU; split_ifs with h1
      · exact (le_max_left _ _).trans (lowerL_le_gain hW F)
      · exact (le_max_right _ _).trans (lowerL_le_gain hW F)
  intro K
  rcases Nat.lt_or_ge F K with h | h
  · have := gain_le_upperU (P := P) hW K
    have := hU K h
    linarith
  · rw [gain_of_upper hW hw, gain_of_upper hW ((wUpper_mono P h).trans hw)]
    exact (best_of_isGreatest P.At_pos hc hF).1 K

/-- **Proposition 3(i), the comparison.** For `N₀ ≥ 1`, the fleet given by the formula is
smaller than `N₀` iff `(1 + w) η(N₀, A_t) < r`. -/
theorem formula_lt_iff (hW : 0 ≤ W) {F N0 : ℕ} (h1 : 1 ≤ N0)
    (hF : IsGreatest {n | n = 0 ∨ r ≤ (1 + P.lam * W) * eta n P.At} F) :
    F < N0 ↔ (1 + P.lam * W) * eta N0 P.At < r := by
  have hc : 0 < 1 + P.lam * W := by have := P.lam_pos; positivity
  constructor
  · intro hlt
    by_contra hge
    exact absurd (hF.2 (Or.inr (not_lt.mp hge))) (by omega)
  · intro hlt
    by_contra hge
    have hle : N0 ≤ F := not_lt.mp hge
    have hN : r ≤ (1 + P.lam * W) * eta F P.At := by
      rcases hF.1 with h | h
      · omega
      · exact h
    have := mul_le_mul_of_nonneg_left (eta_antitone P.At_pos h1 hle) hc.le
    linarith

/-- A fleet whose upper bound is below the lower bound of another fleet is not a best fleet. -/
lemma not_isMaxFleet (hW : 0 ≤ W) {N k : ℕ}
    (h : upperU P N (P.lam * W) - r * N < lowerL P k (P.lam * W) - r * k) :
    ¬ IsMaxFleet P W r N := fun hN => by
  have h1 := gain_le_upperU (P := P) hW N
  have h2 := lowerL_le_gain (P := P) hW k
  have h3 := hN k
  linarith

/-- **Proposition 3(ii).** -/
theorem best_le_of_test (hW : 0 ≤ W) {N0 : ℕ}
    (h : ∀ N, N0 < N → ∃ k ≤ N0,
      upperU P N (P.lam * W) - r * N < lowerL P k (P.lam * W) - r * k)
    {M : ℕ} (hM : IsMaxFleet P W r M) : M ≤ N0 := by
  by_contra hlt
  obtain ⟨k, -, hk⟩ := h M (not_le.mp hlt)
  exact not_isMaxFleet hW hk hM

/-- **Proposition 3(iii).** -/
theorem best_lt_of_test (hW : 0 ≤ W) {N0 : ℕ}
    (h : ∀ N, N0 ≤ N → ∃ k < N0,
      upperU P N (P.lam * W) - r * N < lowerL P k (P.lam * W) - r * k)
    {M : ℕ} (hM : IsMaxFleet P W r M) : M < N0 := by
  by_contra hlt
  obtain ⟨k, -, hk⟩ := h M (not_lt.mp hlt)
  exact not_isMaxFleet hW hk hM

/-- **Proposition 3(iv).** -/
theorem best_gt_of_test (hW : 0 ≤ W) {N0 : ℕ}
    (h : ∀ N ≤ N0, ∃ k, N0 < k ∧
      upperU P N (P.lam * W) - r * N < lowerL P k (P.lam * W) - r * k)
    {M : ℕ} (hM : IsMaxFleet P W r M) : N0 < M := by
  by_contra hlt
  obtain ⟨k, -, hk⟩ := h M (not_lt.mp hlt)
  exact not_isMaxFleet hW hk hM

/-- `U_N ≤ max {A_q, (1 + w) A_t}` for every `N`. -/
theorem upperU_le (hW : 0 ≤ W) (N : ℕ) :
    upperU P N (P.lam * W) ≤ max P.Aq ((1 + P.lam * W) * P.At) := by
  have hq : quickVal P N ≤ P.Aq := by
    unfold quickVal; have := mul_pos P.Aq_pos (erlangB_pos P.Aq_pos N); linarith
  have hB : P.At * (1 - erlangB N P.At) ≤ P.At := by
    have := mul_pos P.At_pos (erlangB_pos P.At_pos N); linarith
  have hw : 0 ≤ P.lam * W := mul_nonneg P.lam_pos.le hW
  unfold upperU
  split_ifs with h1 h2
  · exact hq.trans (le_max_left _ _)
  · exact (mul_le_mul_of_nonneg_left hB (by linarith)).trans (le_max_right _ _)
  · have h1 := not_le.mp h1
    have h2 := not_le.mp h2
    have hd : 0 < wUpper P N - wLower P N := by linarith
    have hs0 : 0 ≤ (P.lam * W - wLower P N) / (wUpper P N - wLower P N) :=
      div_nonneg (by linarith) hd.le
    have hs1 : (P.lam * W - wLower P N) / (wUpper P N - wLower P N) ≤ 1 :=
      (div_le_one hd).mpr (by linarith)
    have ht : teachVal P N (wUpper P N) ≤ P.Aq := by
      have hqA : P.q * P.At = P.Aq := by
        have := P.muT_pos; unfold Rates.q Rates.At Rates.Aq; field_simp
      have h3 := (wUpper_lt P N).le
      have h4 := wUpper_nonneg P N
      calc teachVal P N (wUpper P N) ≤ (1 + wUpper P N) * P.At :=
            mul_le_mul_of_nonneg_left hB (by linarith)
        _ ≤ P.q * P.At := mul_le_mul_of_nonneg_right (by linarith) P.At_pos.le
        _ = P.Aq := hqA
    refine le_trans ?_ (le_max_left _ _)
    have a := mul_le_mul_of_nonneg_left hq (sub_nonneg.mpr hs1)
    have b := mul_le_mul_of_nonneg_left ht hs0
    linarith

/-- **Proposition 3, last claim.** For any target `c`, `U_N - r N < c` holds for all large
`N`, so only finitely many fleets have to be checked in each part. -/
theorem finitely_many_checks (hW : 0 ≤ W) (hr : 0 < r) (c : ℝ) :
    ∃ K : ℕ, ∀ N, K ≤ N → upperU P N (P.lam * W) - r * N < c := by
  obtain ⟨K, hK⟩ := exists_nat_gt ((max P.Aq ((1 + P.lam * W) * P.At) - c) / r)
  refine ⟨K, fun N hN => ?_⟩
  have h1 := upperU_le (P := P) hW N
  have h2 : (K : ℝ) ≤ N := by exact_mod_cast hN
  have h3 := (div_lt_iff₀ hr).mp (hK.trans_le h2)
  linarith

end RobotStaffing
