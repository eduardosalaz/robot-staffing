import RobotStaffingLean.Threshold

/-!
# The steady-state recursion over the learning stages (Lemma 1 of the paper)

`IsPlanValue C δ r Nbar V` says that `V` solves recursion (2): at each stage `d < D` the
maximum over fleets `N ≤ Nbar` and stationary policies is attained and equals `V d`, and at
stage `D` there is no further learning. `exists_planValue` shows that a solution exists.
-/

open Finset

namespace RobotStaffing

/-- Rates by stage of learning: failures do not become more frequent and repairs do not
become slower. -/
structure Curve where
  P : ℕ → Rates
  D : ℕ
  lam_anti : ∀ d < D, (P (d + 1)).lam ≤ (P d).lam
  muQ_mono : ∀ d < D, (P d).muQ ≤ (P (d + 1)).muQ
  muT_mono : ∀ d < D, (P d).muT ≤ (P (d + 1)).muT

lemma Occ.teachRate_nonneg {P : Rates} {N : ℕ} (o : Occ P N) : 0 ≤ o.teachRate :=
  sum_nonneg fun _ _ => mul_nonneg P.muT_pos.le (o.yt_nonneg _)

lemma Occ.teachRate_le {P : Rates} {N : ℕ} (o : Occ P N) : o.teachRate ≤ P.muT := by
  have h1 : ∑ n ∈ range N, P.muT * o.yt (n + 1) ≤ ∑ n ∈ range N, P.muT * o.p (n + 1) :=
    sum_le_sum fun n hn => mul_le_mul_of_nonneg_left
      (by linarith [o.busy n (mem_range.mp hn), o.yq_nonneg (n + 1)]) P.muT_pos.le
  have h2 := o.sum_one
  rw [sum_range_succ'] at h2
  rw [← mul_sum (f := fun n => o.p (n + 1))] at h1
  have h3 : ∑ n ∈ range N, o.p (n + 1) ≤ 1 := by linarith [o.p_nonneg 0]
  have := mul_le_mul_of_nonneg_left h3 P.muT_pos.le
  unfold Occ.teachRate; linarith

/-! ### Output with quick repairs only rises when failures become rarer -/

lemma carried_le {A : ℝ} (hA : 0 < A) (N : ℕ) : A * (1 - erlangB N A) ≤ N := by
  rw [← sum_eta]
  calc ∑ k ∈ range N, eta (k + 1) A ≤ ∑ _k ∈ range N, (1 : ℝ) :=
        sum_le_sum fun k _ => (eta_lt_one hA k).le
    _ = N := by simp

lemma carried_succ {A : ℝ} (hA : 0 < A) (N : ℕ) :
    A * (1 - erlangB (N + 1) A)
      = A * ((N : ℝ) + 1) / ((N : ℝ) + 1 + A - A * (1 - erlangB N A)) := by
  have hb := erlangB_pos hA N
  have h : 0 < (N : ℝ) + 1 + A * erlangB N A := by positivity
  rw [erlangB_succ hA N, show (N : ℝ) + 1 + A - A * (1 - erlangB N A)
    = (N : ℝ) + 1 + A * erlangB N A by ring]
  field_simp; ring

/-- `A (1 - B(N, A))` does not decrease in `A`. -/
lemma carried_mono {A A' : ℝ} (hA : 0 < A) (h : A ≤ A') (N : ℕ) :
    A * (1 - erlangB N A) ≤ A' * (1 - erlangB N A') := by
  have hA' := hA.trans_le h
  induction N with
  | zero => simp
  | succ N ih =>
    rw [carried_succ hA, carried_succ hA']
    have h1 := carried_le hA N
    have h2 := carried_le hA' N
    set R := A * (1 - erlangB N A)
    set R' := A' * (1 - erlangB N A')
    rw [div_le_div_iff₀ (by linarith) (by linarith)]
    have a1 : A * ((N : ℝ) + 1 - R') ≤ A' * ((N : ℝ) + 1 - R) := by
      calc A * ((N : ℝ) + 1 - R') ≤ A * ((N : ℝ) + 1 - R) :=
            mul_le_mul_of_nonneg_left (by linarith) hA.le
        _ ≤ A' * ((N : ℝ) + 1 - R) := mul_le_mul_of_nonneg_right h (by linarith)
    have hN : (0 : ℝ) ≤ (N : ℝ) + 1 := by positivity
    have := mul_le_mul_of_nonneg_left a1 hN
    linarith

section
variable (C : Curve) (δ r : ℝ) (Nbar : ℕ)

/-- Values that can be reached at stage `d` when the next stage is worth `v'`. -/
def stepValues (d : ℕ) (v' : ℝ) : Set ℝ :=
  {x | ∃ N ≤ Nbar, ∃ o : Occ (C.P d) N,
    x = (o.output - r * N + o.teachRate * v') / (δ + o.teachRate)}

/-- Values that can be reached at the last stage. -/
def lastValues : Set ℝ :=
  {x | ∃ N ≤ Nbar, ∃ o : Occ (C.P C.D) N, x = (o.output - r * N) / δ}

/-- `V` solves recursion (2) of the paper. -/
structure IsPlanValue (V : ℕ → ℝ) : Prop where
  last : IsGreatest (lastValues C δ r Nbar) (V C.D)
  step : ∀ d < C.D, IsGreatest (stepValues C δ r Nbar d (V (d + 1))) (V d)

variable {C δ r Nbar} {V : ℕ → ℝ}

lemma ratio_le_iff {a x R v : ℝ} (hδ : 0 < δ) (ha : 0 ≤ a) :
    (R + a * v) / (δ + a) ≤ x ↔ R + (v - x) * a ≤ δ * x := by
  rw [div_le_iff₀ (by linarith)]
  constructor <;> intro h <;> linarith

lemma ratio_eq_iff {a x R v : ℝ} (hδ : 0 < δ) (ha : 0 ≤ a) :
    x = (R + a * v) / (δ + a) ↔ δ * x = R + (v - x) * a := by
  rw [eq_div_iff (by linarith)]
  constructor <;> intro h <;> linarith

/-- **Lemma 1(i), the value.** `δ V(d) = max {R - r N + W_d a}` with `W_d = V(d+1) - V(d)`. -/
theorem planValue_linear (hδ : 0 < δ) (h : IsPlanValue C δ r Nbar V) {d : ℕ} (hd : d < C.D) :
    IsGreatest {x | ∃ N ≤ Nbar, ∃ o : Occ (C.P d) N,
      x = o.output - r * N + (V (d + 1) - V d) * o.teachRate} (δ * V d) := by
  obtain ⟨⟨N, hN, o, ho⟩, hub⟩ := h.step d hd
  refine ⟨⟨N, hN, o, (ratio_eq_iff hδ o.teachRate_nonneg).mp ho⟩, ?_⟩
  rintro _ ⟨M, hM, o', rfl⟩
  exact (ratio_le_iff hδ o'.teachRate_nonneg).mp (hub ⟨M, hM, o', rfl⟩)

/-- **Lemma 1(i), the maximizers.** A fleet and policy attain the maximum in (2) iff they
attain the maximum of `R - r N + W_d a`. -/
theorem planValue_maximizers (hδ : 0 < δ) {d N : ℕ} (o : Occ (C.P d) N) :
    V d = (o.output - r * N + o.teachRate * V (d + 1)) / (δ + o.teachRate) ↔
      δ * V d = o.output - r * N + (V (d + 1) - V d) * o.teachRate :=
  ratio_eq_iff hδ o.teachRate_nonneg

lemma output_le_quick {P : Rates} {N : ℕ} (o : Occ P N) :
    o.output ≤ P.Aq * (1 - erlangB N P.Aq) := by
  have := value_le_gain le_rfl o
  rw [gain_quick] at this
  simpa [Occ.value] using this

lemma neverTeach_teachRate (P : Rates) (N : ℕ) : (neverTeach P N).teachRate = 0 := by
  simp [Occ.teachRate, neverTeach, ofRule]

lemma neverTeach_output (P : Rates) (N : ℕ) :
    (neverTeach P N).output = P.Aq * (1 - erlangB N P.Aq) := by
  have := value_neverTeach P N 0
  simpa [Occ.value] using this

/-- Quick repairs forever are worth at most the maximum. -/
lemma quick_le_step {d : ℕ} {v' x : ℝ} (h : IsGreatest (stepValues C δ r Nbar d v') x)
    {N : ℕ} (hN : N ≤ Nbar) :
    ((C.P d).Aq * (1 - erlangB N (C.P d).Aq) - r * N) / δ ≤ x :=
  h.2 ⟨N, hN, neverTeach _ N, by rw [neverTeach_teachRate, neverTeach_output]; simp⟩

lemma quick_le_last {x : ℝ} (h : IsGreatest (lastValues C δ r Nbar) x) {N : ℕ}
    (hN : N ≤ Nbar) :
    ((C.P C.D).Aq * (1 - erlangB N (C.P C.D).Aq) - r * N) / δ ≤ x :=
  h.2 ⟨N, hN, neverTeach _ N, by rw [neverTeach_output]⟩

lemma Aq_mono {d : ℕ} (hd : d < C.D) : (C.P d).Aq ≤ (C.P (d + 1)).Aq :=
  div_le_div₀ (C.P (d + 1)).muQ_pos.le (C.muQ_mono d hd) (C.P (d + 1)).lam_pos
    (C.lam_anti d hd)

lemma quick_next (hδ : 0 < δ) (h : IsPlanValue C δ r Nbar V) {d : ℕ} (hd : d < C.D) {N : ℕ}
    (hN : N ≤ Nbar) : (C.P d).Aq * (1 - erlangB N (C.P d).Aq) - r * N ≤ δ * V (d + 1) := by
  have h1 := carried_mono (C.P d).Aq_pos (Aq_mono hd) N
  have h2 : ((C.P (d + 1)).Aq * (1 - erlangB N (C.P (d + 1)).Aq) - r * N) / δ
      ≤ V (d + 1) := by
    rcases Nat.lt_or_ge (d + 1) C.D with h' | h'
    · exact quick_le_step (h.step (d + 1) h') hN
    · have e : d + 1 = C.D := by omega
      rw [e]; exact quick_le_last h.last hN
  rw [div_le_iff₀ hδ] at h2
  linarith

/-- **Lemma 1(ii).** `V(d) ≤ V(d+1)`, so `W_d ≥ 0`. -/
theorem planValue_mono (hδ : 0 < δ) (h : IsPlanValue C δ r Nbar V) {d : ℕ} (hd : d < C.D) :
    V d ≤ V (d + 1) := by
  obtain ⟨⟨N, hN, o, ho⟩, -⟩ := h.step d hd
  have h1 := (ratio_eq_iff hδ o.teachRate_nonneg).mp ho
  have h2 := output_le_quick o
  have h3 := quick_next hδ h hd hN
  by_contra hlt
  have hlt := not_le.mp hlt
  have h4 := mul_nonneg (sub_nonneg.mpr hlt.le) o.teachRate_nonneg
  have h5 := mul_lt_mul_of_pos_left hlt hδ
  linarith

/-! ### Existence of a solution -/

/-- `max_{N ≤ Nbar} (G_N - r N)`. -/
noncomputable def bestProfit (P : Rates) (r : ℝ) (Nbar : ℕ) (W : ℝ) : ℝ :=
  (range (Nbar + 1)).sup' ⟨0, by simp⟩ fun N => gain P N W - r * N

lemma le_bestProfit (P : Rates) (r W : ℝ) {N Nbar : ℕ} (hN : N ≤ Nbar) :
    gain P N W - r * N ≤ bestProfit P r Nbar W :=
  le_sup' (fun N : ℕ => gain P N W - r * N) (mem_range.mpr (by omega))

lemma exists_bestProfit (P : Rates) (r W : ℝ) (Nbar : ℕ) :
    ∃ N ≤ Nbar, bestProfit P r Nbar W = gain P N W - r * N := by
  obtain ⟨N, hN, h⟩ := exists_mem_eq_sup' (s := range (Nbar + 1)) ⟨0, by simp⟩
    fun N : ℕ => gain P N W - r * N
  exact ⟨N, by have := mem_range.mp hN; omega, h⟩

lemma continuousOn_bestProfit (P : Rates) (r : ℝ) (Nbar : ℕ) :
    ContinuousOn (bestProfit P r Nbar) (Set.Ici 0) := by
  refine (LipschitzOnWith.of_le_add_mul ⟨P.muT, P.muT_pos.le⟩ fun x hx y hy => ?_).continuousOn
  obtain ⟨N, hN, h⟩ := exists_bestProfit P r x Nbar
  obtain ⟨o, ho⟩ := exists_optimal (P := P) N (Set.mem_Ici.mp hx)
  have h1 := value_le_gain (Set.mem_Ici.mp hy) o
  have h2 := le_bestProfit P r y hN
  have h3 : (x - y) * o.teachRate ≤ P.muT * dist x y := by
    rw [Real.dist_eq, mul_comm P.muT]
    exact (mul_le_mul_of_nonneg_right (le_abs_self _) o.teachRate_nonneg).trans
      (mul_le_mul_of_nonneg_left o.teachRate_le (abs_nonneg _))
  rw [h, gain_eq_of_optimal ho]
  have h4 : o.value x = o.value y + (x - y) * o.teachRate := by unfold Occ.value; ring
  change o.value x - r * N ≤ bestProfit P r Nbar y + P.muT * dist x y
  linarith

/-- One step of the recursion has a maximum. -/
lemma exists_step (hδ : 0 < δ) (d : ℕ) (v' : ℝ)
    (hq : ∀ N ≤ Nbar, (C.P d).Aq * (1 - erlangB N (C.P d).Aq) - r * N ≤ δ * v') :
    ∃ x, IsGreatest (stepValues C δ r Nbar d v') x := by
  have hle : min 0 v' ≤ v' := min_le_right _ _
  obtain ⟨x, ⟨-, hx⟩, hf⟩ : (0 : ℝ) ∈
      (fun x => bestProfit (C.P d) r Nbar (v' - x) - δ * x) '' Set.Icc (min 0 v') v' := by
    apply intermediate_value_Icc' hle
    · have h1 : ContinuousOn (fun x : ℝ => v' - x) (Set.Icc (min 0 v') v') := by fun_prop
      have h2 : Set.MapsTo (fun x : ℝ => v' - x) (Set.Icc (min 0 v') v') (Set.Ici 0) :=
        fun x hx => Set.mem_Ici.mpr (sub_nonneg.mpr hx.2)
      have h3 : ContinuousOn (fun x : ℝ => δ * x) (Set.Icc (min 0 v') v') := by fun_prop
      exact ((continuousOn_bestProfit (C.P d) r Nbar).comp h1 h2).sub h3
    · constructor
      · obtain ⟨N, hN, h⟩ := exists_bestProfit (C.P d) r (v' - v') Nbar
        have := hq N hN
        simp only [sub_self] at h ⊢
        rw [h, gain_quick]; linarith
      · have h := le_bestProfit (C.P d) r (v' - min 0 v') (Nat.zero_le Nbar)
        have h0 : gain (C.P d) 0 (v' - min 0 v') = 0 := by
          rw [gain_eq_of_optimal (o := alwaysTeach (C.P d) 0)
            (fun o => by rw [value_zero_fleet, value_zero_fleet]), value_zero_fleet]
        have : δ * min 0 v' ≤ 0 :=
          mul_nonpos_of_nonneg_of_nonpos hδ.le (min_le_left _ _)
        rw [h0] at h
        simp only [Nat.cast_zero, mul_zero, sub_zero] at h
        linarith
  have hf : bestProfit (C.P d) r Nbar (v' - x) = δ * x := by simp only at hf; linarith
  have hW : 0 ≤ v' - x := by linarith
  obtain ⟨N, hN, h⟩ := exists_bestProfit (C.P d) r (v' - x) Nbar
  obtain ⟨o, ho⟩ := exists_optimal (P := C.P d) N hW
  refine ⟨x, ⟨N, hN, o, (ratio_eq_iff hδ o.teachRate_nonneg).mpr ?_⟩, ?_⟩
  · rw [← hf, h, gain_eq_of_optimal ho]; unfold Occ.value; ring
  · rintro _ ⟨M, hM, o', rfl⟩
    rw [ratio_le_iff hδ o'.teachRate_nonneg, ← hf]
    have h1 := value_le_gain hW o'
    have h2 := le_bestProfit (C.P d) r (v' - x) hM
    unfold Occ.value at h1
    linarith

lemma exists_last (hδ : 0 < δ) : ∃ x, IsGreatest (lastValues C δ r Nbar) x := by
  obtain ⟨N, hN, h⟩ := exists_bestProfit (C.P C.D) r 0 Nbar
  refine ⟨bestProfit (C.P C.D) r Nbar 0 / δ, ⟨N, hN, neverTeach _ N, ?_⟩, ?_⟩
  · rw [h, gain_quick, neverTeach_output]
  · rintro _ ⟨M, hM, o, rfl⟩
    have h1 := le_bestProfit (C.P C.D) r 0 hM
    rw [gain_quick] at h1
    have h2 := output_le_quick o
    exact div_le_div_of_nonneg_right (by linarith) hδ.le

/-- Backward construction: the value `k` stages before the last one. -/
noncomputable def backward (C : Curve) (δ r : ℝ) (Nbar : ℕ) : ℕ → ℝ
  | 0 => sSup (lastValues C δ r Nbar)
  | k + 1 => sSup (stepValues C δ r Nbar (C.D - (k + 1)) (backward C δ r Nbar k))

/-- Recursion (2) has a solution, so Lemma 1 is not vacuous. -/
theorem exists_planValue (C : Curve) {δ : ℝ} (hδ : 0 < δ) (r : ℝ) (Nbar : ℕ) :
    ∃ V, IsPlanValue C δ r Nbar V := by
  have h0 : IsGreatest (lastValues C δ r Nbar) (backward C δ r Nbar 0) := by
    obtain ⟨x, hx⟩ := exists_last (C := C) (r := r) (Nbar := Nbar) hδ
    simp only [backward]; rwa [hx.csSup_eq]
  have key : ∀ k < C.D,
      IsGreatest (stepValues C δ r Nbar (C.D - (k + 1)) (backward C δ r Nbar k))
        (backward C δ r Nbar (k + 1)) := by
    intro k
    induction k with
    | zero =>
      intro hk
      obtain ⟨x, hx⟩ := exists_step (C := C) (r := r) (Nbar := Nbar) hδ (C.D - (0 + 1))
        (backward C δ r Nbar 0) (fun N hN => by
          have h1 := quick_le_last h0 hN
          have h2 := carried_mono (C.P (C.D - (0 + 1))).Aq_pos
            (Aq_mono (C := C) (show C.D - (0 + 1) < C.D by omega)) N
          rw [show C.D - (0 + 1) + 1 = C.D by omega] at h2
          rw [div_le_iff₀ hδ] at h1; linarith)
      simp only [backward] at hx ⊢; rwa [hx.csSup_eq]
    | succ k ih =>
      intro hk
      have ih := ih (by omega)
      obtain ⟨x, hx⟩ := exists_step (C := C) (r := r) (Nbar := Nbar) hδ (C.D - (k + 1 + 1))
        (backward C δ r Nbar (k + 1)) (fun N hN => by
          have h1 := quick_le_step ih hN
          have h2 := carried_mono (C.P (C.D - (k + 1 + 1))).Aq_pos
            (Aq_mono (C := C) (show C.D - (k + 1 + 1) < C.D by omega)) N
          rw [show C.D - (k + 1 + 1) + 1 = C.D - (k + 1) by omega] at h2
          rw [div_le_iff₀ hδ] at h1; linarith)
      have e : backward C δ r Nbar (k + 1 + 1)
          = sSup (stepValues C δ r Nbar (C.D - (k + 1 + 1)) (backward C δ r Nbar (k + 1))) := rfl
      rw [e, hx.csSup_eq]; exact hx
  refine ⟨fun d => backward C δ r Nbar (C.D - d), by simpa using h0, fun d hd => ?_⟩
  have := key (C.D - (d + 1)) (by omega)
  rwa [show C.D - (C.D - (d + 1) + 1) = d by omega,
    show C.D - (d + 1) + 1 = C.D - d by omega] at this

end

end RobotStaffing
