import RobotStaffingLean.Fleet

/-!
# The threshold rule for a fixed fleet (Proposition 1 of the paper)

The optimality equations are solved directly. For a trial gain `G`, the equations for
`n = N, N-1, …, 1` determine the losses `Δ_N, …, Δ_1` one after the other, and the equation
for `n = 0` holds for some `G` by the intermediate value theorem. No general theory of
Markov decision processes is used.
-/

open Finset

namespace RobotStaffing

variable (P : Rates) (W : ℝ)

/-- `ψ(y) = max {μq y, μt (W + y)}`: the best the operator can do in a state with loss `y`. -/
noncomputable def psi (y : ℝ) : ℝ := max (P.muQ * y) (P.muT * (W + y))
/-- The inverse of `ψ`. -/
noncomputable def psiInv (z : ℝ) : ℝ := min (z / P.muQ) (z / P.muT - W)

lemma psi_strictMono : StrictMono (psi P W) := fun a b h =>
  max_lt_max (mul_lt_mul_of_pos_left h P.muQ_pos)
    (mul_lt_mul_of_pos_left (by linarith) P.muT_pos)

lemma psi_psiInv (z : ℝ) : psi P W (psiInv P W z) = z := by
  have hq := P.muQ_pos
  have ht := P.muT_pos
  unfold psi psiInv
  rcases le_total (z / P.muQ) (z / P.muT - W) with h | h
  · rw [min_eq_left h, mul_div_cancel₀ _ hq.ne', max_eq_left]
    have := mul_le_mul_of_nonneg_left h ht.le
    rw [mul_sub, mul_div_cancel₀ _ ht.ne'] at this
    linarith
  · rw [min_eq_right h]
    have e : P.muT * (W + (z / P.muT - W)) = z := by field_simp; ring
    rw [e, max_eq_right]
    have := mul_le_mul_of_nonneg_left h hq.le
    rwa [mul_div_cancel₀ _ hq.ne'] at this

lemma continuous_psiInv : Continuous (psiInv P W) := by unfold psiInv; fun_prop

/-- `Δ_{N-j}` as a function of the trial gain `G`. -/
noncomputable def lossFrom (G : ℝ) : ℕ → ℝ
  | 0 => psiInv P W G
  | j + 1 => psiInv P W (G - ((j : ℝ) + 1) * (1 - P.lam * lossFrom G j))

lemma continuous_lossFrom (j : ℕ) : Continuous fun G => lossFrom P W G j := by
  induction j with
  | zero => exact continuous_psiInv P W
  | succ j ih =>
    simp only [lossFrom]
    exact (continuous_psiInv P W).comp (by fun_prop)

/-- With `G = 0` all losses are at most `-W`. -/
lemma lossFrom_zero_le (hW : 0 ≤ W) (j : ℕ) : lossFrom P W 0 j ≤ -W := by
  have hl := P.lam_pos
  induction j with
  | zero => simp [lossFrom, psiInv]
  | succ j ih =>
    have h1 : 0 ≤ ((j : ℝ) + 1) * (1 - P.lam * lossFrom P W 0 j) := by
      have : P.lam * lossFrom P W 0 j ≤ P.lam * (-W) := mul_le_mul_of_nonneg_left ih hl.le
      have : 0 ≤ P.lam * W := by positivity
      have : 0 ≤ 1 - P.lam * lossFrom P W 0 j := by linarith
      positivity
    simp only [lossFrom, psiInv]
    refine (min_le_right _ _).trans ?_
    have : (0 - ((j : ℝ) + 1) * (1 - P.lam * lossFrom P W 0 j)) / P.muT ≤ 0 :=
      div_nonpos_of_nonpos_of_nonneg (by linarith) P.muT_pos.le
    linarith

/-- With `G = ψ(1/λ)` all losses equal `1/λ`. -/
lemma lossFrom_top (j : ℕ) : lossFrom P W (psi P W (1 / P.lam)) j = 1 / P.lam := by
  have inv : psiInv P W (psi P W (1 / P.lam)) = 1 / P.lam :=
    (psi_strictMono P W).injective (psi_psiInv P W _)
  induction j with
  | zero => exact inv
  | succ j ih =>
    simp only [lossFrom, ih]
    rw [mul_one_div_cancel P.lam_pos.ne', sub_self, mul_zero, sub_zero, inv]

/-- The optimality equations of the fixed-fleet problem, equations (A.1) and (A.2). -/
structure OptEqs (N : ℕ) (G : ℝ) (D : ℕ → ℝ) : Prop where
  zero : G = (N : ℝ) - N * P.lam * D 1
  succ : ∀ n < N, G = ((N : ℝ) - (n + 1 : ℕ)) - ((N : ℝ) - (n + 1 : ℕ)) * P.lam * D (n + 2)
      + psi P W (D (n + 1))

variable {P W}

/-- The optimality equations have a solution with ordered losses. -/
theorem exists_optEqs {N : ℕ} (hN : 1 ≤ N) (hW : 0 ≤ W) :
    ∃ G D, OptEqs P W N G D ∧ -W < D 1 ∧ (∀ n, 1 ≤ n → n < N → D n ≤ D (n + 1)) ∧
      D N ≤ 1 / P.lam := by
  have hl := P.lam_pos
  have hNr : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hw : 0 ≤ P.lam * W := by positivity
  -- the equation for `n = 0`
  have htop : 0 ≤ psi P W (1 / P.lam) :=
    (mul_pos P.muQ_pos (one_div_pos.mpr hl)).le.trans (le_max_left _ _)
  obtain ⟨G, ⟨hG0, hG1⟩, hG⟩ : (0 : ℝ) ∈
      (fun G => (N : ℝ) * (1 - P.lam * lossFrom P W G (N - 1)) - G) ''
        Set.Icc 0 (psi P W (1 / P.lam)) := by
    have hc : Continuous fun G => (N : ℝ) * (1 - P.lam * lossFrom P W G (N - 1)) - G := by
      have := continuous_lossFrom P W (N - 1); fun_prop
    apply intermediate_value_Icc' htop hc.continuousOn
    constructor
    · simp only [lossFrom_top, mul_one_div_cancel hl.ne', sub_self, mul_zero, zero_sub]
      linarith
    · have h := mul_le_mul_of_nonneg_left (lossFrom_zero_le P W hW (N - 1)) hl.le
      have : 0 ≤ 1 - P.lam * lossFrom P W 0 (N - 1) := by linarith
      simp only [sub_zero]; positivity
  simp only at hG
  -- facts on the backward sequence
  have hle : ∀ j, lossFrom P W G j ≤ 1 / P.lam ∧ lossFrom P W G (j + 1) ≤ lossFrom P W G j := by
    have psi0 : psi P W (lossFrom P W G 0) = G := psi_psiInv P W G
    have psiS : ∀ j, psi P W (lossFrom P W G (j + 1))
        = G - ((j : ℝ) + 1) * (1 - P.lam * lossFrom P W G j) := fun j => psi_psiInv P W _
    have y : ∀ {x : ℝ}, x ≤ 1 / P.lam → 0 ≤ 1 - P.lam * x := fun {x} hx => by
      have := mul_le_mul_of_nonneg_left hx hl.le
      rw [mul_one_div_cancel hl.ne'] at this; linarith
    intro j
    induction j with
    | zero =>
      have h0 : lossFrom P W G 0 ≤ 1 / P.lam :=
        (psi_strictMono P W).le_iff_le.mp (by rw [psi0]; exact hG1)
      refine ⟨h0, (psi_strictMono P W).le_iff_le.mp ?_⟩
      rw [psi0, psiS 0]
      have := y h0
      push_cast; linarith
    | succ j ih =>
      have h1 := ih.2.trans ih.1
      refine ⟨h1, (psi_strictMono P W).le_iff_le.mp ?_⟩
      rw [psiS (j + 1), psiS j]
      have ya := y ih.1
      have yb := y h1
      have := mul_le_mul_of_nonneg_left ih.2 hl.le
      have hj : (0 : ℝ) ≤ j := j.cast_nonneg
      push_cast
      nlinarith [mul_nonneg hj (sub_nonneg.mpr this)]
  let D : ℕ → ℝ := fun n => lossFrom P W G (N - n)
  have hmono : ∀ n, 1 ≤ n → n < N → D n ≤ D (n + 1) := fun n _ hn => by
    have := (hle (N - (n + 1))).2
    rwa [show N - (n + 1) + 1 = N - n by omega] at this
  have heq : OptEqs P W N G D := by
    refine ⟨by simp only [D]; linarith, fun n hn => ?_⟩
    rcases Nat.lt_or_ge (n + 1) N with h | h
    · obtain ⟨j, rfl⟩ : ∃ j, N = n + 2 + j := ⟨N - (n + 2), by omega⟩
      simp only [D]
      rw [show n + 2 + j - (n + 1) = j + 1 by omega, show n + 2 + j - (n + 2) = j by omega]
      simp only [lossFrom, psi_psiInv]
      push_cast; ring
    · obtain rfl : n + 1 = N := by omega
      simp only [D, Nat.sub_self, lossFrom, psi_psiInv]; ring
  refine ⟨G, D, heq, ?_, hmono, by simpa [D] using (hle 0).1⟩
  -- the lower bound on `Δ_1`
  by_contra hcon
  have hcon := not_lt.mp hcon
  have hpsi : psi P W (D 1) ≤ 0 := by
    refine max_le ?_ ?_
    · exact mul_nonpos_of_nonneg_of_nonpos P.muQ_pos.le (by linarith)
    · exact mul_nonpos_of_nonneg_of_nonpos P.muT_pos.le (by linarith)
  have h0 := heq.zero
  have h1 := heq.succ 0 (by omega)
  have hD1 : P.lam * D 1 ≤ P.lam * (-W) := mul_le_mul_of_nonneg_left hcon hl.le
  have h2 : ((N : ℝ) - 1) * (P.lam * D 1) ≤ ((N : ℝ) - 1) * (P.lam * D 2) := by
    rcases Nat.lt_or_ge 1 N with h | h
    · exact mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left (hmono 1 le_rfl h) hl.le) (by linarith)
    · obtain rfl : N = 1 := by omega
      simp
  push_cast at h1
  linarith

/-- A solution of the optimality equations bounds every policy, and a rule that uses the
better repair in every state attains the bound. -/
lemma optimal_of_optEqs {N : ℕ} {G : ℝ} {D : ℕ → ℝ} (h : OptEqs P W N G D)
    (hpos : ∀ n, 1 ≤ n → n ≤ N → 0 ≤ W + D n) (teach : ℕ → Bool)
    (hrule : ∀ n, 1 ≤ n → n ≤ N → (teach n = true ↔ P.muQ * D n ≤ P.muT * (W + D n))) :
    (ofRule P N teach).IsOptimal W ∧ (ofRule P N teach).value W = G := by
  have hval : (ofRule P N teach).value W = G := by
    rw [Occ.value_eq _ W G D (fun n => psi P W (D n)) h.zero h.succ, add_eq_left]
    refine sum_eq_zero fun n hn => ?_
    have hr := hrule (n + 1) (by omega) (by have := mem_range.mp hn; omega)
    unfold psi
    by_cases ht : teach (n + 1) = true
    · rw [max_eq_right (hr.mp ht)]; simp [ofRule, ht]
    · rw [max_eq_left (not_le.mp (fun hh => ht (hr.mpr hh))).le]; simp [ofRule, ht]
  refine ⟨fun o => ?_, hval⟩
  rw [hval, o.value_eq W G D (fun n => psi P W (D n)) h.zero h.succ, add_le_iff_nonpos_right]
  refine sum_nonpos fun n hn => ?_
  have hn := mem_range.mp hn
  have hp : 0 ≤ psi P W (D (n + 1)) :=
    (mul_nonneg P.muT_pos.le (hpos (n + 1) (by omega) (by omega))).trans (le_max_right _ _)
  have h1 := mul_le_mul_of_nonneg_left
    (le_max_left (P.muQ * D (n + 1)) (P.muT * (W + D (n + 1)))) (o.yq_nonneg (n + 1))
  have h2 := mul_le_mul_of_nonneg_left
    (le_max_right (P.muQ * D (n + 1)) (P.muT * (W + D (n + 1)))) (o.yt_nonneg (n + 1))
  have h3 := mul_le_mul_of_nonneg_right (o.busy n hn) hp
  unfold psi at *
  linarith

/-- The rule that teaches when at most `m` robots are broken. -/
noncomputable def thresholdRule (P : Rates) (N m : ℕ) : Occ P N :=
  ofRule P N fun n => decide (n ≤ m)

/-- **Proposition 1.** For every fleet `N ≥ 1` and `W ≥ 0` some threshold rule is optimal
among all stationary policies, and the losses are ordered:
`-W < Δ_1 ≤ … ≤ Δ_N ≤ 1/λ`. The last claim of the proposition (`w ≥ q - 1`) is `gain_teach`. -/
theorem threshold_optimal {N : ℕ} (hN : 1 ≤ N) (hW : 0 ≤ W) :
    ∃ m ≤ N, ∃ G D, (thresholdRule P N m).IsOptimal W ∧ (thresholdRule P N m).value W = G ∧
      OptEqs P W N G D ∧ -W < D 1 ∧ (∀ n, 1 ≤ n → n < N → D n ≤ D (n + 1)) ∧
      D N ≤ 1 / P.lam := by
  obtain ⟨G, D, heq, hlow, hmono, hup⟩ := exists_optEqs (P := P) hN hW
  have hmono' : ∀ i j, 1 ≤ i → i ≤ j → j ≤ N → D i ≤ D j := by
    intro i j hi hij
    induction j, hij using Nat.le_induction with
    | base => intro _; exact le_rfl
    | succ j hj ih => intro h; exact (ih (by omega)).trans (hmono j (by omega) (by omega))
  classical
  let S := (range (N + 1)).filter fun n => n = 0 ∨ P.muQ * D n ≤ P.muT * (W + D n)
  have hS : S.Nonempty := ⟨0, by simp [S]⟩
  have hm := S.max'_mem hS
  set m := S.max' hS
  have hmN : m ≤ N := by have := (mem_filter.mp hm).1; have := mem_range.mp this; omega
  have hrule : ∀ n, 1 ≤ n → n ≤ N →
      (decide (n ≤ m) = true ↔ P.muQ * D n ≤ P.muT * (W + D n)) := by
    intro n hn hnN
    rw [decide_eq_true_iff]
    constructor
    · intro hnm
      have hmm : P.muQ * D m ≤ P.muT * (W + D m) := by
        rcases (mem_filter.mp hm).2 with h | h
        · omega
        · exact h
      have := mul_le_mul_of_nonneg_left (hmono' n m hn hnm hmN) (sub_nonneg.mpr P.muT_lt.le)
      linarith
    · intro h
      exact S.le_max' n (mem_filter.mpr ⟨mem_range.mpr (by omega), Or.inr h⟩)
  have hpos : ∀ n, 1 ≤ n → n ≤ N → 0 ≤ W + D n := fun n hn hnN => by
    have := hmono' 1 n le_rfl hn hnN; linarith
  obtain ⟨h1, h2⟩ := optimal_of_optEqs heq hpos _ hrule
  exact ⟨m, hmN, G, D, h1, h2, heq, hlow, hmono, hup⟩

/-- Some policy is optimal for every fleet, including the empty one. -/
theorem exists_optimal (N : ℕ) (hW : 0 ≤ W) : ∃ o : Occ P N, o.IsOptimal W := by
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · exact ⟨alwaysTeach P 0, fun o => by rw [value_zero_fleet, value_zero_fleet]⟩
  · obtain ⟨m, -, _, _, h, -⟩ := threshold_optimal (P := P) hN hW
    exact ⟨_, h⟩

/-- `G_N` bounds the value of every policy. -/
lemma value_le_gain {N : ℕ} (hW : 0 ≤ W) (o : Occ P N) : o.value W ≤ gain P N W := by
  obtain ⟨o', h⟩ := exists_optimal (P := P) N hW
  rw [gain_eq_of_optimal h]; exact h o

end RobotStaffing
